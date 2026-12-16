# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RatchetTopK: Zero-fallback monotonic streaming exact Top-K prefill engine for Blackwell."""

import functools
import math
import os
import random

import cutlass
import cutlass.cute as cute
import torch
from cutlass import testing

from ..api import DTYPES
from ..mqa_logits_util import KernelLaunch
from .crossing_precounted import compile_selector as compile_fp8_final_selector
from .crossing_precounted_mxfp4 import compile_selector as compile_mxfp4_final_selector
from .fp4_safe_filter import FP4PrefillMQALogitsKernel
from .fp8_safe_filter import FP8PrefillMQALogitsKernel
from .queue_recovery_compile import _compile_gemm as compile_recovery_k4
from .ratchet_seed import (
    compile_ratchet_dense_w0_fallback,
    compile_ratchet_dense_w0_selector,
    compile_ratchet_seed_selector,
    compile_ratchet_setup,
)


def _env_flag(name: str, default: bool) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "on", "yes")


def _default_final_wave_chunks(
    final_tiles: int, heads: int, is_mxfp4: bool
) -> int:
    """L2-resident final-wave chunk count keeping each chunk <= ~25-37 MB on B200.

    FP8 key+scale = 33.8 KiB/tile (128B K + 4B scale x 256 keys).
    MXFP4 key+sf  = 17.4 KiB/tile (64B FP4 K + 4B UE8M0 SF x 256 keys).
    """
    env = os.environ.get("FLASHINFER_RATCHET_W3_CHUNKS", "").strip()
    if env:
        return max(1, int(env))
    if not _env_flag("FLASHINFER_RATCHET_L2_CHUNK_EXTENDED", True):
        return 3 if ((not is_mxfp4) and heads == 64 and final_tiles > 1600) else 1
    if is_mxfp4:
        return 2 if final_tiles > 2048 else 1
    if final_tiles <= 1024:
        return 1
    if final_tiles <= 2200:
        return 2
    if heads == 32 and final_tiles > 3000:
        return 4
    return 3


def _geometric_wave_ranges(
    nt: int, top_k: int, schedule: str = "fast", is_mxfp4: bool = False
):
    """Compute balanced geometric 256-key tile wave ranges [(start, count), ...]."""
    assert schedule in ("fast", "safe_jump", "jump", "legacy")
    if schedule == "jump":
        return _jump_wave_ranges(nt, top_k)
    if schedule == "legacy":
        if top_k <= 512:
            if nt <= 320:
                cuts = [16, 64]
            elif nt <= 768:
                cuts = [24, 120]
            elif nt <= 1536:
                cuts = [16, 64, 256]
            elif nt <= 2560:
                cuts = [32, 128, 512]
            else:
                cuts = [32, 128, 512, 1536]
        elif top_k <= 1024:
            if nt <= 640:
                cuts = [32, 128]
            elif nt <= 1536:
                cuts = [32, 128, 448]
            else:
                w0 = ((max(48, nt // 64) + 3) // 4) * 4
                cuts = [w0, 4 * w0, 16 * w0]
        else:
            if nt <= 1280:
                cuts = [64, 256]
            elif nt <= 2400:
                cuts = [64, 256, 768]
            else:
                cuts = [64, 256, 1024]
    else:
        # Closed-form geometric schedule derived from the fixed 9.0*K candidate capacity:
        #   w0 fits 100% inside Dense W0 SMEM (32 tiles for K>=1024 or K=512 at nt>=512,
        #   16 tiles for K=512 at nt<512), eliminating the unnecessary 4th wave at 133K
        #   and 5th wave at 1M for K=512 while doubling W0 sample coverage at R_max=5.1.
        # R_max = 5.1 keeps 1M at 4 waves (128^(1/3) = 5.04 <= 5.1) while guaranteeing
        # bounded expansion ratios across arbitrary N in [16K, 1M] with zero piecewise cliffs.
        use_k512_w0_32 = _env_flag("FLASHINFER_RATCHET_K512_W0_32", True)
        k512_min_nt_env = os.environ.get("FLASHINFER_RATCHET_K512_W0_32_MIN_NT", "")
        k512_w0_32_min_nt = int(k512_min_nt_env or "512")
        use_fp8_mid_w0_16 = (
            (not is_mxfp4)
            and (top_k == 512)
            and (648 < nt < 1600)
            and (not k512_min_nt_env)
        )
        w0 = (
            32
            if (
                top_k > 512
                or (
                    use_k512_w0_32
                    and nt >= k512_w0_32_min_nt
                    and not use_fp8_mid_w0_16
                )
            )
            else 16
        )
        r_max = float(os.environ.get("FLASHINFER_RATCHET_R_MAX", "5.1") or "5.1")
        def balanced_cuts(first):
            if nt <= first:
                return []
            ratio_total = nt / float(first)
            intervals = max(1, int(math.ceil(math.log(ratio_total) / math.log(r_max))))
            # Keep 3-wave (intervals==2) expansion ratio <= 4.5x for W0<=32 so the
            # 160K-208K physical-N cliff (e.g. DS-V4-Pro 768K, nt=774) avoids W0->W1 overflow.
            if first <= 32 and intervals == 2 and ratio_total > 20.25:
                intervals = 3
            gen_align = _env_flag("FLASHINFER_RATCHET_ST_GENERAL_ALIGN", True)
            align = 8 if ((nt % 8 == 0 or gen_align) and nt >= 64) else 1
            rem = (nt % 8) if (gen_align and align == 8) else 0
            result = [first]
            for step in range(1, intervals):
                raw = first * (ratio_total ** (step / float(intervals)))
                c = rem + int(round((raw - rem) / align)) * align
                c = max(result[-1] + align, min(nt - align, c))
                if c < nt and c > result[-1]:
                    result.append(c)
            return result

        cuts = balanced_cuts(w0)
        w0_48_min_k = 512 if _env_flag("FLASHINFER_RATCHET_W0_48_ALL_K", False) else 1024
        if top_k >= w0_48_min_k and _env_flag("FLASHINFER_RATCHET_W0_48", False):
            candidate = balanced_cuts(48)
            bounds_48 = candidate + [nt]
            # Grow W0 only when it removes a complete wave. Check the actual
            # aligned ratios; rounding must not silently weaken the 5.1 bound.
            if (
                candidate
                and len(candidate) < len(cuts)
                and all(b <= r_max * a for a, b in zip(bounds_48, bounds_48[1:]))
            ):
                cuts = candidate
    bounds = [0] + [min(nt, c) for c in cuts if c < nt] + [nt]
    if len(bounds) < 3 and nt >= 2:
        bounds = [0, max(1, nt // 2), nt]
    return [(bounds[i], bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)]


def _jump_wave_ranges(nt: int, top_k: int):
    """Compact 2/3-wave ranges for opt-in ``schedule='jump'`` (low-tie regimes).

    Keeps intermediate wave ratios <= 4.5x (e.g. 32->144 at 1M K=2048) to avoid
    intermediate-wave overflows, then jumps into the final wave with a cluster-aware
    certified threshold.
    """
    if top_k <= 512:
        if nt <= 768:
            cuts = [16]
        elif nt <= 2560:
            cuts = [16, 80]
        else:
            cuts = [16, 96]
    elif top_k <= 1024:
        if nt <= 1280:
            cuts = [32]
        else:
            cuts = [24, 128]
    else:
        if nt <= 1280:
            cuts = [48]
        elif nt <= 2400:
            cuts = [32, 144]
        else:
            cuts = [32, 144]
    bounds = [0] + [min(nt, c) for c in cuts if c < nt] + [nt]
    if len(bounds) < 3 and nt >= 2:
        bounds = [0, max(1, nt // 2), nt]
    return [(bounds[i], bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)]


def _stratify_split(items: list[int], take_n: int, rng: random.Random):
    """Stratified split of an ordered list into `take_n` picks and remainder."""
    n_rem = len(items)
    picked = []
    rest = []
    for i in range(take_n):
        lo = (i * n_rem) // take_n
        hi = ((i + 1) * n_rem) // take_n
        pick = rng.randrange(lo, hi)
        picked.append(items[pick])
        for j in range(lo, hi):
            if j != pick:
                rest.append(items[j])
    return picked, rest


def _build_supertile_wave_lists(
    nt: int,
    wave_ranges: list[tuple[int, int]],
    st_from: int,
    final_tm: int,
    w2_tm: int,
    seed: int,
    sort_waves: bool,
) -> list[list[int]]:
    """Build exact disjoint stratified tile/super-tile wave lists.

    Supports fine 256-key prefix waves W0..W_{W-2} with final super-tile W_{W-1}
    (`w2_tm == 1`), and optional `w2_tm in (4, 8)` on W_{W-2} (keeping W0..W_{W-3}
    at fine 256-key stratified granularity).
    """
    rng = random.Random(seed)
    num_super = nt // final_tm
    rem_tail = nt % final_tm
    tail_256 = list(range(num_super * final_tm, nt))
    prefix_super_n = (sum(t for _, t in wave_ranges[:st_from]) - rem_tail) // final_tm
    prefix_st, super_st = _stratify_split(list(range(num_super)), prefix_super_n, rng)

    if w2_tm > 1 and st_from == len(wave_ranges) - 1 and len(wave_ranges) >= 3:
        sub_ratio = final_tm // w2_tm
        prefix_w2 = [st * sub_ratio + off for st in prefix_st for off in range(sub_ratio)]
        fine_w2_n = (sum(t for _, t in wave_ranges[:-2]) - rem_tail) // w2_tm
        p_fine_st, w2_st = _stratify_split(prefix_w2, fine_w2_n, rng)
        rem_256 = [st * w2_tm + off for st in p_fine_st for off in range(w2_tm)] + tail_256
        wave_lists = []
        for wi in range(len(wave_ranges) - 3):
            w_n = wave_ranges[wi][1]
            w_tiles, rem_256 = _stratify_split(rem_256, w_n, rng)
            rng.shuffle(w_tiles)
            wave_lists.append(w_tiles)
        rng.shuffle(rem_256)
        wave_lists.append(rem_256)
        rng.shuffle(w2_st)
        wave_lists.append(w2_st)
        rng.shuffle(super_st)
        wave_lists.append(super_st)
    else:
        prefix_256 = [st * final_tm + off for st in prefix_st for off in range(final_tm)] + tail_256
        rem_256 = prefix_256
        wave_lists = []
        for wi in range(st_from - 1):
            w_n = wave_ranges[wi][1]
            w_tiles, rem_256 = _stratify_split(rem_256, w_n, rng)
            rng.shuffle(w_tiles)
            wave_lists.append(w_tiles)
        rng.shuffle(rem_256)
        wave_lists.append(rem_256)
        rng.shuffle(super_st)
        st_cur = 0
        for _, t in wave_ranges[st_from:]:
            cnt_st = t // final_tm
            wave_lists.append(super_st[st_cur : st_cur + cnt_st])
            st_cur += cnt_st

    if sort_waves:
        for wl in wave_lists:
            wl.sort()
    return wave_lists


def _compute_jump_rank(
    top_k: int, scanned_tiles: int, total_tiles: int, *, z_cluster: float = 11.0
) -> int:
    """Cluster-aware conservative jump rank inside the scanned prefix.

    Real LLM attention keys cluster spatially inside 256-key tiles (~2.5-3x larger
    sampling std than i.i.d. keys). Using z_cluster=10-11 over the i.i.d. hypergeometric
    std (~3.5-4.5 effective cluster sigmas) keeps real-capture underflow near zero while
    halving final-wave candidate writes.
    """
    f = scanned_tiles / float(total_tiles)
    mu = top_k * f
    sigma = math.sqrt(max(1.0, mu * (1.0 - f)))
    rank = int(math.ceil(mu + z_cluster * sigma)) + 16
    return min(top_k - 1, max(16, rank))


@functools.lru_cache(maxsize=64)
def _compile_mxfp4_ratchet_k2(
    init_cursor: int,
    strict_gt: bool,
    max_smem_tiles: int,
    cand_cols: int,
    remove_sf_transpose: bool,
    sms: int,
    signature,
    use_relu_trick: bool = True,
    pdl: bool = True,
    w0_dense: bool = False,
    dense_gate_offset: int = 0,
    tile_mult: int = 1,
    resume_cursor: bool = False,
    streaming_store: bool = False,
    sorted_tiles: bool = False,
    kv_stages: int = 4,
    hoist_tiles: bool = False,
    fp4_int_mask: int = 0,
    fp4_lean_pipe: bool = False,
    fp4_qstages2: bool = False,
    fp4_static_math: bool = False,
    fp4_fast_cursor: bool = False,
):
    attrs = dict(
        pdl=pdl,
        offsets32=True,
        qsa_weights=0,
        qsa_unit_scale=False,
        num_heads=32,
        head_dim=128,
        num_sms=sms * 2,
        epi_dtype=cutlass.Float32,
        output_dtype=cutlass.Float32,
        mode="filter",
        top_k=512,
        capacity=cand_cols,
        splits=1,
        packed=False,
        sample_size=512,
        use_relu_trick=use_relu_trick,
        remove_online_sf_transpose=remove_sf_transpose,
        use_batched_store=False,
        num_umma_stages=1,
        num_kv_stages=kv_stages,
        max_w_in_reg=32,
        num_epi_subtiles=1,
        math_registers=112,
        store_registers=32,
        full_q_blocks=True,
        weights_prepared=use_relu_trick,
        branchless_publish=False,
        num_q_stages=2 if fp4_qstages2 else 1,
        glm_mid_kv=True,
        glm_dual_kv=True,
        glm_pair_skip_empty=True,
        glm_direct_bounds=True,
        ratchet_max_smem_tiles=max_smem_tiles,
        ratchet_init_cursor=init_cursor,
        ratchet_strict_gt=strict_gt,
        ratchet_w0_dense=w0_dense,
        ratchet_dense_gate_offset=dense_gate_offset,
        ratchet_tile_mult=tile_mult,
        ratchet_resume_cursor=resume_cursor,
        ratchet_streaming_store=streaming_store,
        ratchet_sorted_tiles=sorted_tiles,
        ratchet_hoist_tiles=hoist_tiles,
        ratchet_fp4_int_mask=fp4_int_mask,
        ratchet_fp4_lean_pipe=bool(fp4_lean_pipe),
        ratchet_fp4_static_math=bool(fp4_static_math),
        ratchet_fp4_fast_cursor=bool(fp4_fast_cursor),
    )
    if not use_relu_trick and DTYPES[signature[4][0]] == cutlass.BFloat16:
        attrs["weight_dtype"] = cutlass.BFloat16
    tensors = []
    for i, (d, shape) in enumerate(signature):
        if i == len(signature) - 1:
            t = cute.runtime.make_fake_compact_tensor(
                DTYPES[d], (1, cute.sym_int()), stride_order=(1, 0), assumed_align=16
            )
        elif i == len(signature) - 2:
            t = cute.runtime.make_fake_tensor(
                DTYPES[d],
                (cute.sym_int(), cand_cols),
                stride=(cand_cols, 1),
                assumed_align=16,
            )
        elif i == len(signature) - 7:
            dims = tuple(cute.sym_int() if x < 0 else x for x in shape)
            t = cute.runtime.make_fake_tensor(
                DTYPES[d], dims, stride=(cute.sym_int64(), 1), assumed_align=16
            )
        else:
            dims = tuple(cute.sym_int() if x < 0 else x for x in shape)
            order = tuple(reversed(range(len(shape))))
            if i in (2, 3, 4):
                order = (1, 0, 2) if i == 2 else (0, 1)
            t = cute.runtime.make_fake_compact_tensor(
                DTYPES[d], dims, stride_order=order, assumed_align=16
            )
        tensors.append(t)
    return cute.compile(
        FP4PrefillMQALogitsKernel(**attrs),
        *tensors,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.lru_cache(maxsize=64)
def _compile_fp8_ratchet_k2(
    heads: int,
    top_k: int,
    init_cursor: int,
    strict_gt: bool,
    max_smem_tiles: int,
    cand_cols: int,
    sms: int,
    signature,
    use_relu_trick: bool = True,
    pdl: bool = True,
    pair_queries: bool = False,
    flash_epi: bool = False,
    splits: int = 1,
    offsets32: bool = False,
    tile_mult: int = 1,
    w0_dense: bool = False,
    resume_cursor: bool = False,
    dense_gate_offset: int = 0,
    streaming_store: bool = False,
    sorted_tiles: bool = False,
    interleave_queries: bool = False,
    h32_int_relu: bool = False,
    h64_int_relu: bool = True,
    kv_stages: int = 4,
    h32_static_loop: bool = False,
    h32_sms_mult: int = 1,
    h64_int_mask: int = 0,
    h32_int_mask: int = 0,
    h32_qstages2: bool = False,
    h32_direct_sync: bool = False,
    h32_static_unroll: int = 4,
    h32_direct_bounds: bool = False,
    h64_epi1: bool = False,
):
    eff_h32_unroll = (
        min(int(h32_static_unroll), (2 * tile_mult) // splits)
        if tile_mult >= 4
        else int(h32_static_unroll)
    )
    attrs = dict(
        pdl=pdl,
        offsets32=offsets32,
        qsa_weights=0,
        qsa_unit_scale=False,
        num_heads=heads,
        head_dim=128,
        num_sms=sms,
        epi_dtype=cutlass.Float32,
        output_dtype=cutlass.Float32,
        mode="filter",
        top_k=top_k,
        capacity=cand_cols,
        splits=splits,
        packed=False,
        sample_size=512,
        use_relu_trick=use_relu_trick,
        umma_n=256,
        max_umma_pipeline=True,
        max_w_in_reg=heads,
        num_epi_subtiles=2 if heads == 64 else 1,
        math_registers=112,
        store_registers=32,
        weights_prepared=use_relu_trick,
        full_q_blocks=True,
        ratchet_max_smem_tiles=max_smem_tiles,
        ratchet_init_cursor=init_cursor,
        ratchet_strict_gt=strict_gt,
        ratchet_tile_mult=tile_mult,
        ratchet_w0_dense=w0_dense,
        ratchet_resume_cursor=resume_cursor,
        ratchet_dense_gate_offset=dense_gate_offset,
        ratchet_streaming_store=streaming_store,
        ratchet_sorted_tiles=sorted_tiles,
        ratchet_interleave_queries=interleave_queries,
        ratchet_h32_int_relu=h32_int_relu,
        ratchet_h32_int_mask=h32_int_mask if heads == 32 else 0,
        ratchet_h64_int_mask=h64_int_mask if heads == 64 else 0,
        ratchet_h32_static_unroll=eff_h32_unroll,
        ratchet_h32_direct_bounds=h32_direct_bounds,
        ratchet_h64_epi1=h64_epi1 if heads == 64 else False,
        num_kv_stages=kv_stages,
    )
    if heads == 32:
        # Dense W0 spills with six KV stages on SM100; filter waves retain
        # the requested pipeline depth.
        if w0_dense:
            attrs["num_kv_stages"] = 4
        attrs.update(
            num_epi_subtiles=4 if (pair_queries or flash_epi) else 2,
            glm_skip_empty=True,
            dsv4_aligned_k=True,
            glm_single_q_stage=(top_k == 512 and not h32_qstages2),
            num_sms=(
                sms
                if splits == 1
                else (
                    (sms * h32_sms_mult if interleave_queries and not w0_dense else sms)
                    if top_k == 2048
                    else sms * 2
                )
            ),
        )
        if pair_queries:
            attrs.update(glm_pair_queries=True, q_stage_override=2 if h32_qstages2 else 1)
        if interleave_queries or (top_k == 512 and h32_qstages2):
            attrs["q_stage_override"] = 2 if h32_qstages2 else 1
        if (interleave_queries or top_k == 512) and not w0_dense and h32_static_loop:
            attrs["static_main_loop"] = True
        if h32_direct_sync:
            attrs["dsv4_direct_sync"] = True
    else:
        # With static_main_loop=True (compile-time _FixedStage barriers), dsv4_alias_kv +
        # dsv4_direct_sync saved ~2.5ms on H64 1M B200 (62.23ms -> 59.65ms).
        attrs.update(
            dsv4_aligned_k=True,
            dsv4_alias_kv=True,
            dsv4_direct_sync=True,
            static_main_loop=True,
        )
        if use_relu_trick and (top_k == 2048 or h64_int_relu):
            attrs.update(dsv4_integer_period=32)
        if top_k == 2048 and use_relu_trick and dense_gate_offset and tile_mult == 8:
            # The H64 fallback aliases its two KV buffers, leaving room for six stages.
            attrs["num_kv_stages"] = max(int(kv_stages), 6)
    if not use_relu_trick and DTYPES[signature[3][0]] == cutlass.BFloat16:
        attrs["weight_dtype"] = cutlass.BFloat16

    tensors = []
    for i, (d, shape) in enumerate(signature):
        if i == len(signature) - 1:
            t = cute.runtime.make_fake_compact_tensor(
                DTYPES[d], (1, cute.sym_int()), stride_order=(1, 0), assumed_align=16
            )
        elif i == len(signature) - 2:
            t = cute.runtime.make_fake_tensor(
                DTYPES[d],
                (cute.sym_int(), cand_cols),
                stride=(cand_cols, 1),
                assumed_align=16,
            )
        elif i == len(signature) - 7:
            dims = tuple(cute.sym_int() if x < 0 else x for x in shape)
            t = cute.runtime.make_fake_tensor(
                DTYPES[d], dims, stride=(cute.sym_int64(), 1), assumed_align=16
            )
        else:
            dims = tuple(cute.sym_int() if x < 0 else x for x in shape)
            order = tuple(reversed(range(len(shape))))
            t = cute.runtime.make_fake_compact_tensor(
                DTYPES[d], dims, stride_order=order, assumed_align=16
            )
        tensors.append(t)
    compile_opts = "--enable-tvm-ffi" + (
        " --ptxas-options=--maxrregcount=112"
        if (heads != 32 and h64_epi1)
        else (" --ptxas-options=--maxrregcount=96" if heads != 32 else "")
    )
    return cute.compile(
        FP8PrefillMQALogitsKernel(**attrs),
        *tensors,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=compile_opts,
    )


class RatchetTopK:
    """Zero-fallback monotonic streaming exact Top-K prefill engine for MXFP4 and FP8.

    Exposes the same stage & buffer contract (`output`, `counts`, `recovery_queue`,
    `stages`, `run()`) as `ThrowawayTopK` so it plugs directly into
    `_CapacitySelectiveTopKPlan` and `FP8MQATopKWrapper(strategy="ratchet")`.
    """

    def __init__(
        self,
        q,
        k,
        weights,
        starts,
        ends,
        *,
        k_scale,
        q_scale=None,
        top_k: int = 512,
        logits_dtype=torch.float32,
        deterministic: bool = False,
        sort: bool = False,
        math_mode: str = "relu_fast",
        out=None,
        pdl: bool = True,
        bank_span: int = 0,
        prepare_sf: bool = True,
        seed: int = 2026,
        schedule: str = "safe_jump",
        **_ignored,
    ):
        if logits_dtype != torch.float32:
            raise ValueError("strategy='ratchet' currently requires logits_dtype=torch.float32")
        if math_mode not in ("relu_fast", "relu_strict"):
            raise ValueError("strategy='ratchet' supports math_mode 'relu_fast' or 'relu_strict'")

        is_mxfp4 = q_scale is not None
        m = q.shape[0]
        heads = q.shape[1]
        n = k.shape[0]
        if is_mxfp4:
            if heads != 32 or top_k != 512:
                raise ValueError("MXFP4 RatchetTopK requires num_heads=32 and top_k=512")
            if q.shape[2] != 64 or k.shape[1] != 64:
                raise ValueError("MXFP4 RatchetTopK requires packed head_dim=128 (64 bytes)")
        else:
            if heads not in (32, 64) or q.shape[2] != 128 or k.shape[1] != 128:
                raise ValueError("FP8 RatchetTopK requires num_heads in (32, 64) and head_dim=128")
            if top_k not in (512, 1024, 2048):
                raise ValueError("FP8 RatchetTopK supports top_k in (512, 1024, 2048)")

        qtile = 128 // heads
        if m % qtile != 0 or n % 256 != 0:
            raise ValueError(
                f"RatchetTopK requires M divisible by {qtile} and N divisible by 256; got M={m}, N={n}"
            )

        dev = q.device
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        nt = n // 256
        use_relu_trick = math_mode == "relu_fast"

        self.m, self.n, self.nt = m, n, nt
        self.heads, self.top_k, self.qtile = heads, top_k, qtile
        self.qkv_dtype = "mxfp4" if is_mxfp4 else "fp8"
        self.deterministic = bool(deterministic)
        self.sort = bool(sort)
        self.pdl = bool(pdl)
        self.dev = dev
        self.starts = starts.contiguous().to(torch.int32)
        self.ends = ends.contiguous().to(torch.int32)
        self.output = (
            out
            if out is not None
            else torch.full((m, top_k), -1, device=dev, dtype=torch.int32)
        )

        smem_compact_env = (
            os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT", "0").strip().lower()
        )
        phase4a_enabled_env = (
            os.environ.get("FLASHINFER_RATCHET_PHASE4A", "1").strip().lower()
            in ("1", "true", "on", "yes")
        )
        self.use_smem_compact = (
            smem_compact_env in ("1", "true", "on", "yes")
            and ((not is_mxfp4) or phase4a_enabled_env)
            and (
                heads == 64
                or is_mxfp4
                or os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_ARCH", "twopass").strip().lower() == "twopass"
            )
            and (nt >= 512)
            and (m >= 16)
            and (
                (
                    (
                        (nt >= 1024)
                        if heads == 64
                        else (nt >= 1536 if is_mxfp4 else nt >= 768)
                    )
                    if m >= 8192
                    else ((not is_mxfp4) and nt >= 1280)
                )
                or int(os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", "0") or "0") != 0
            )
        )
        eff_schedule = os.environ.get("FLASHINFER_RATCHET_SCHEDULE") or schedule
        assert eff_schedule in ("fast", "safe_jump", "jump", "legacy")
        if self.deterministic or nt < 512:
            if eff_schedule in ("safe_jump", "jump"):
                eff_schedule = "fast"

        self.schedule = eff_schedule
        self.wave_ranges = _geometric_wave_ranges(
            nt, top_k, schedule=eff_schedule, is_mxfp4=is_mxfp4
        )
        self._compact_owners = ()

        # Threshold + halved-weight contiguous storage (+2 optional gate slots for SMEM-Compact W3 & W2)
        w_off = (m + 31) // 32 * 32
        self._dense_gate_offset = (w_off + m * heads) if self.use_smem_compact else 0
        self._dense_gate_w2_offset = (w_off + m * heads + 1) if self.use_smem_compact else 0
        self._thresh_storage = torch.empty(
            w_off + m * heads + (2 if self.use_smem_compact else 0),
            device=dev,
            dtype=torch.float32,
        )
        if self.use_smem_compact:
            self._thresh_storage[self._dense_gate_offset : self._dense_gate_offset + 2].zero_()
        self.thresholds = self._thresh_storage[:m]
        self.prepared_w_flat = self._thresh_storage[w_off : w_off + m * heads]
        self.weights_flat = weights.contiguous().reshape(-1)
        self.counts_0 = torch.empty(m, device=dev, dtype=torch.int32)
        self.counts_a = torch.empty(m, device=dev, dtype=torch.int32)
        self.counts_b = torch.empty(m, device=dev, dtype=torch.int32)
        self.counts = self.counts_0  # Alias for _CapacitySelectiveTopKPlan compatibility
        self.samples = torch.zeros((m, 288), device=dev, dtype=torch.float32)

        self.use_jump = eff_schedule in ("safe_jump", "jump")
        self.use_multijump = eff_schedule == "safe_jump"
        self.w0_jump_cert = "centered"
        self.seed_jump_cert = (
            os.environ.get("FLASHINFER_RATCHET_SEED_JUMP_CERT", "centered")
            or "centered"
        ).strip().lower()
        assert self.seed_jump_cert in ("centered", "uncentered")
        self.max_dense_w0_keys = (
            8192 if (top_k >= 1024 or self.wave_ranges[0][1] > 16) else 4096
        )
        w0_48_min_k = 512 if _env_flag("FLASHINFER_RATCHET_W0_48_ALL_K", False) else 1024
        if (
            top_k >= w0_48_min_k
            and eff_schedule in ("fast", "safe_jump")
            and self.wave_ranges[0][1] == 48
            and _env_flag("FLASHINFER_RATCHET_W0_48", False)
        ):
            self.max_dense_w0_keys = 12288
        w0_jump_min_k = int(
            os.environ.get("FLASHINFER_RATCHET_W0_JUMP_MIN_K", "512") or "512"
        )
        self.use_w0_jump = (
            eff_schedule == "safe_jump"
            and len(self.wave_ranges) >= 3
            and top_k >= w0_jump_min_k
            and (self.wave_ranges[0][1] * 256) <= self.max_dense_w0_keys
        )
        self.use_sort_waves = _env_flag("FLASHINFER_RATCHET_SORT_WAVES", True)
        self.use_streaming_store = _env_flag(
            "FLASHINFER_RATCHET_STREAMING_STORE", True
        )
        self.use_causal_exit = self.use_sort_waves and _env_flag(
            "FLASHINFER_RATCHET_CAUSAL_EXIT", True
        )
        self.use_seed_tail4 = _env_flag("FLASHINFER_RATCHET_SEED_TAIL4", True)
        self.use_h32_k2048_interleave = _env_flag(
            "FLASHINFER_RATCHET_H32_K2048_INTERLEAVE", True
        )
        self.use_h32_int_relu = _env_flag("FLASHINFER_RATCHET_H32_INT_RELU", False)
        self.h32_int_mask = int(
            os.environ.get("FLASHINFER_RATCHET_H32_INT_MASK", "0x11111111")
            or "0x11111111",
            0,
        )
        self.h64_int_mask = int(
            os.environ.get("FLASHINFER_RATCHET_H64_INT_MASK", "0") or "0", 0
        )
        self.fp4_int_mask = int(
            os.environ.get("FLASHINFER_RATCHET_FP4_INT_MASK", "0xFF000000")
            or "0xFF000000",
            0,
        )
        self.h32_splits1 = _env_flag("FLASHINFER_RATCHET_H32_SPLITS1", True)
        self.h32_qstages2 = _env_flag("FLASHINFER_RATCHET_H32_QSTAGES2", False)
        self.h32_direct_sync = _env_flag("FLASHINFER_RATCHET_H32_DIRECT_SYNC", True)
        self.h32_static_unroll = int(
            os.environ.get("FLASHINFER_RATCHET_H32_STATIC_UNROLL", "4") or "4"
        )
        assert self.h32_static_unroll in (4, 8, 16)
        self.h32_direct_bounds = _env_flag(
            "FLASHINFER_RATCHET_H32_DIRECT_BOUNDS", False
        )
        self.h64_epi1 = _env_flag("FLASHINFER_RATCHET_H64_EPI1", True)
        self.h32_static_loop = _env_flag("FLASHINFER_RATCHET_H32_STATIC_LOOP", True)
        self.h32_sms_mult = int(os.environ.get("FLASHINFER_RATCHET_H32_SMS_MULT", "1") or "1")
        assert self.h32_sms_mult in (1, 2)
        self.use_h64_int_relu = _env_flag("FLASHINFER_RATCHET_H64_INT_RELU", True)
        self.fp8_kv_stages = int(
            os.environ.get("FLASHINFER_RATCHET_KV_STAGES", "6") or "6"
        )
        if heads == 64:
            self.fp8_kv_stages = int(
                os.environ.get("FLASHINFER_RATCHET_H64_KV_STAGES", str(self.fp8_kv_stages))
                or str(self.fp8_kv_stages)
            )
        self.use_fp4_hoist_tiles = _env_flag("FLASHINFER_RATCHET_FP4_HOIST_TILES", True)
        self.use_fp4_lean_pipe = _env_flag("FLASHINFER_RATCHET_FP4_LEAN_PIPE", True)
        self.use_fp4_qstages2 = _env_flag("FLASHINFER_RATCHET_FP4_QSTAGES2", False)
        self.use_fp4_static_math = _env_flag("FLASHINFER_RATCHET_FP4_STATIC_MATH", True)
        self.use_fp4_fast_cursor = _env_flag("FLASHINFER_RATCHET_FP4_FAST_CURSOR", True)
        self.use_fp4_causal_exit = self.use_sort_waves and _env_flag(
            "FLASHINFER_RATCHET_FP4_CAUSAL_EXIT", self.use_causal_exit
        )
        self.use_k3_zoom = _env_flag("FLASHINFER_RATCHET_K3_ZOOM", True)
        self.use_k1024_cache8 = _env_flag("FLASHINFER_RATCHET_K1024_CACHE8", True)
        self.use_fp4_streaming_store = _env_flag(
            "FLASHINFER_RATCHET_FP4_STREAMING_STORE", False
        )
        # Keep W_{last-1} (W2) at fine 256-key granularity by default: w2_tm=4/8 collapses W0+W1
        # into 16-40 coarse contiguous blocks (26K-52K blind gaps), causing K4=11..72 recovery spikes
        # on DS-V3.2 L30 and DS-V4.1-Flash DVC_unseen, while W3 final_tile_mult retains super-tile speed.
        fp4_w2_tm_env = int(
            os.environ.get("FLASHINFER_RATCHET_FP4_W2_TM", "1") or "1"
        )
        default_fp8_w2_tm = 1
        w2_tm_env = int(
            os.environ.get("FLASHINFER_RATCHET_W2_TM", str(default_fp8_w2_tm))
            or str(default_fp8_w2_tm)
        )
        assert fp4_w2_tm_env in (0, 1, 4, 8)
        assert w2_tm_env in (0, 1, 4, 8)
        self.w2_tm_req = fp4_w2_tm_env if is_mxfp4 else w2_tm_env
        self.fp4_kv_stages = int(
            os.environ.get("FLASHINFER_RATCHET_FP4_KV_STAGES", "4") or "4"
        )
        assert self.fp8_kv_stages in (4, 6, 8)
        assert self.fp4_kv_stages in (4, 6, 8)
        self.jump_cfgs = {}
        if self.use_jump:
            self.jump_wave_idx = len(self.wave_ranges) - 2
            z_cluster = 11.0 if eff_schedule == "safe_jump" else 10.0
            z_emp = 4.0 if eff_schedule == "safe_jump" else 0.0
            if top_k == 512 and eff_schedule == "safe_jump":
                k512_jz = float(
                    os.environ.get("FLASHINFER_RATCHET_K512_JUMP_Z", "5.5") or "5.5"
                )
                k512_je = float(
                    os.environ.get("FLASHINFER_RATCHET_K512_JUMP_EMP", "3.0") or "3.0"
                )
                if k512_jz > 0.0:
                    z_cluster = k512_jz
                if k512_je > 0.0:
                    z_emp = k512_je
            jump_waves = (
                list(range(1, len(self.wave_ranges) - 1))
                if (self.use_multijump and len(self.wave_ranges) >= 4)
                else [self.jump_wave_idx]
            )
            if self.use_w0_jump and 0 not in jump_waves:
                jump_waves = [0] + jump_waves
            for jw in jump_waves:
                scanned_tiles = sum(c for _, c in self.wave_ranges[: jw + 1])
                target_tiles = sum(c for _, c in self.wave_ranges[: jw + 2])
                jr1 = _compute_jump_rank(
                    top_k, scanned_tiles, target_tiles, z_cluster=z_cluster
                )
                f_scan = scanned_tiles / float(target_tiles)
                jump_mu = int(math.ceil(top_k * f_scan))
                sigma_iid = math.sqrt(max(1.0, top_k * f_scan * (1.0 - f_scan)))
                if eff_schedule == "safe_jump":
                    jr2 = min(
                        int(top_k * 0.72),
                        max(
                            jr1 + 1,
                            int(math.ceil(top_k * f_scan + 26.0 * sigma_iid)) + 16,
                        ),
                    )
                else:
                    jr2 = 0
                j_rcfg = (jr2 << 16) | (jr1 & 0xFFFF)
                jump_z2_1mf = (
                    min(32767, int(math.ceil(z_emp * z_emp * (1.0 - f_scan) * 1024.0)))
                    if z_emp > 0.0
                    else 0
                )
                j_ccfg = (jump_z2_1mf << 16) | (jump_mu & 0xFFFF)
                self.jump_cfgs[jw] = (j_rcfg, j_ccfg)
                if jw == self.jump_wave_idx:
                    self.jump_rank = jr1
                    self.jump_rank2 = jr2
                    self.jump_rank_cfg = j_rcfg
                    self.jump_cert_cfg = j_ccfg
        else:
            self.jump_wave_idx = -1
            self.jump_rank = 0
            self.jump_rank2 = 0
            self.jump_rank_cfg = 0
            self.jump_cert_cfg = 0
        self.dummy_queue = torch.zeros(
            (max(m + 2, len(self.wave_ranges) * (m // qtile) + 2),),
            device=dev,
            dtype=torch.int32,
        )
        self.recovery_queue = torch.zeros((m // qtile + 2,), device=dev, dtype=torch.int32)
        self.recovery_counters = torch.zeros((m // qtile,), device=dev, dtype=torch.int32)

        # Deterministic CPU-seeded random tile permutation.
        # When all wave boundaries align to 8 (2,048-key super-tiles = 16 KV-128 blocks),
        # keep ALL prefix waves W0..W_{W-2} at fine 256-key granularity (stratified across
        # the full sequence so 16K buried needles & contiguous tie blocks never miss the
        # prefix) and run the giant final wave W_{W-1} at 2,048-key super-tile granularity
        # (hoisted sTiles LDS + 256 KiB contiguous TMA):
        #   - FP8 H64: final wave on all aligned configs.
        #   - FP8 H32 & MXFP4 H32: final wave when prefix >= 160 tiles.
        use_h32_k2048_st = (not self.use_smem_compact) and _env_flag(
            "FLASHINFER_RATCHET_H32_K2048_SUPERTILE", False
        )
        h32_k2048_tm_env = int(
            os.environ.get("FLASHINFER_RATCHET_H32_K2048_TM", "4") or "4"
        )
        assert h32_k2048_tm_env in (0, 1, 4, 8)
        h32_k2048_tm = (
            h32_k2048_tm_env
            if h32_k2048_tm_env > 0
            else (8 if use_h32_k2048_st else 1)
        )
        # MXFP4 lean_pipe/static_math/fast_cursor already eliminates per-tile overhead at tm=1 while
        # avoiding 2K super-tile sampling gaps (0-K4 on 15/15 DS-V4.1-Flash captures vs K4=2 on L20 DVC).
        use_fp4_st = (not self.use_smem_compact) and _env_flag(
            "FLASHINFER_RATCHET_FP4_SUPERTILE", False
        )
        req_tm = (
            h32_k2048_tm
            if ((not is_mxfp4) and heads == 32 and top_k == 2048)
            else (8 if ((not is_mxfp4) or use_fp4_st) else 1)
        )
        st_gen_align = (not self.use_smem_compact) and _env_flag(
            "FLASHINFER_RATCHET_ST_GENERAL_ALIGN", True
        )
        rem_tail = (nt % req_tm) if (req_tm > 1) else 0
        prefix_sum_final = (
            sum(t for _, t in self.wave_ranges[:-1]) if len(self.wave_ranges) >= 2 else 0
        )
        aligned_tm = (
            req_tm > 1
            and (len(self.wave_ranges) >= 2)
            and (
                (
                    (prefix_sum_final >= rem_tail)
                    and ((prefix_sum_final - rem_tail) % req_tm == 0)
                    and (self.wave_ranges[-1][1] % req_tm == 0)
                )
                if st_gen_align
                else (
                    (nt % req_tm == 0)
                    and all(
                        (s % req_tm == 0) and (t % req_tm == 0)
                        for s, t in self.wave_ranges
                    )
                )
            )
        )
        if aligned_tm and (not is_mxfp4) and heads == 64:
            self.supertile_from_wave = len(self.wave_ranges) - 1
        elif (
            aligned_tm
            and heads == 32
            and sum(t for _, t in self.wave_ranges[:-1]) >= 160
        ):
            self.supertile_from_wave = len(self.wave_ranges) - 1
        else:
            self.supertile_from_wave = len(self.wave_ranges)

        self.final_tile_mult = req_tm if self.supertile_from_wave < len(self.wave_ranges) else 1
        fine_w2_sum = (
            sum(t for _, t in self.wave_ranges[:-2])
            if len(self.wave_ranges) >= 4
            else 0
        )
        w2_aligned = (
            (
                (fine_w2_sum >= rem_tail)
                and ((fine_w2_sum - rem_tail) % self.w2_tm_req == 0)
                and (self.wave_ranges[-2][1] % self.w2_tm_req == 0)
            )
            if (st_gen_align and self.w2_tm_req > 1)
            else (
                self.w2_tm_req > 1
                and all(
                    (s % self.w2_tm_req == 0) and (t % self.w2_tm_req == 0)
                    for s, t in self.wave_ranges
                )
            )
        )
        self.w2_tile_mult = (
            self.w2_tm_req
            if (
                self.w2_tm_req > 1
                and not self.use_smem_compact
                and self.final_tile_mult >= self.w2_tm_req
                and self.final_tile_mult % self.w2_tm_req == 0
                and self.supertile_from_wave == len(self.wave_ranges) - 1
                and len(self.wave_ranges) >= 4
                and w2_aligned
            )
            else 1
        )
        if self.final_tile_mult > 1:
            tm = self.final_tile_mult
            st_from = self.supertile_from_wave
            wave_lists = _build_supertile_wave_lists(
                nt,
                self.wave_ranges,
                st_from,
                tm,
                self.w2_tile_mult,
                seed,
                self.use_sort_waves,
            )
            self.waves = [
                torch.tensor(wl, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
                for wl in wave_lists
            ]
            fine_end = (st_from - 1) if self.w2_tile_mult > 1 else st_from
            max_smem_tiles = (
                (max(t for _, t in self.wave_ranges[:fine_end]) + 31) // 32
            ) * 32
            self.w2_max_smem_tiles = (
                ((self.wave_ranges[-2][1] // self.w2_tile_mult + 31) // 32) * 32
                if self.w2_tile_mult > 1
                else max_smem_tiles
            )
            self.final_max_smem_tiles = (
                (max(t // tm for _, t in self.wave_ranges[st_from:]) + 31) // 32
            ) * 32
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            perm = torch.randperm(nt, generator=gen, dtype=torch.int32).to(dev)
            self.waves = [
                (
                    perm[s : s + t].sort().values
                    if self.use_sort_waves
                    else perm[s : s + t]
                )
                .unsqueeze(0)
                .contiguous()
                .clone()
                for s, t in self.wave_ranges
            ]
            max_smem_tiles = ((max(t for _, t in self.wave_ranges) + 31) // 32) * 32
            self.w2_max_smem_tiles = max_smem_tiles
            self.final_max_smem_tiles = max_smem_tiles

        # L2-resident final-wave K2 chunking for long sequences whose final-wave K
        # working set (> ~35 MB) evicts B200 L2 cache across persistent Q-block waves.
        # Sub-waves share the exact same threshold & self.buf via ratchet_resume_cursor=True
        # (zero extra K3 stages, bit-identical candidate multiset). When waves are sorted
        # ascending, each chunk sweeps one physically contiguous ~25-37 MB K region.
        if self.use_smem_compact:
            chunk_threshold = 1024
            default_chunks = "2" if self.wave_ranges[-1][1] <= 1600 else "3"
            w3_chunks_n = int(
                os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_W3_CHUNKS")
                or default_chunks
            )
            self.compact_w3_chunks = (
                w3_chunks_n if self.wave_ranges[-1][1] > chunk_threshold else 1
            )
            if (not is_mxfp4) and (heads == 32):
                # Dense fallback uses the same L2-resident final-wave chunks as dense J,
                # while Probe+Gather independently partition expanded 256-key tiles via compact_w3_chunks.
                w3_chunks_n = _default_final_wave_chunks(
                    self.wave_ranges[-1][1], heads, False
                )
                do_chunk = len(self.waves) >= 2 and w3_chunks_n >= 2
            else:
                do_chunk = (
                    (not is_mxfp4)
                    and (heads == 64)
                    and len(self.waves) >= 2
                    and w3_chunks_n >= 2
                    and self.wave_ranges[-1][1] > chunk_threshold
                )
        else:
            w3_chunks_n = _default_final_wave_chunks(
                self.wave_ranges[-1][1], heads, is_mxfp4
            )
            self.compact_w3_chunks = 1
            do_chunk = len(self.waves) >= 2 and w3_chunks_n >= 2

        if do_chunk:
            last_w = self.waves[-1]
            L = last_w.shape[1]
            c_n = min(w3_chunks_n, L)
            self.final_wave_chunks = [
                last_w[:, (i * L) // c_n : ((i + 1) * L) // c_n].contiguous().clone()
                for i in range(c_n)
            ]
            if self.final_tile_mult > 1:
                other_st = [
                    t // self.final_tile_mult
                    for _, t in self.wave_ranges[self.supertile_from_wave : -1]
                ]
                max_st_c = max(
                    [ch.shape[1] for ch in self.final_wave_chunks] + other_st
                )
                self.final_max_smem_tiles = ((max_st_c + 31) // 32) * 32
            elif not self.use_smem_compact:
                other_t = [t for _, t in self.wave_ranges[:-1]]
                max_ch_t = max(ch.shape[1] for ch in self.final_wave_chunks)
                self.final_max_smem_tiles = ((max_ch_t + 31) // 32) * 32
                max_smem_tiles = ((max(other_t + [max_ch_t]) + 31) // 32) * 32
        else:
            self.final_wave_chunks = [self.waves[-1]]

        fp8_splits = (
            1
            if (
                not is_mxfp4
                and heads == 32
                and self.h32_splits1
                and m >= 8192
                and not self.use_smem_compact
            )
            else (2 if (not is_mxfp4 and heads == 32 and n >= 32 * top_k) else 1)
        )
        num_banks = 8 if (is_mxfp4 or fp8_splits == 2) else 4
        if bank_span <= 0:
            if is_mxfp4:
                bank_span = 2048 if num_banks == 4 else 1024
            elif num_banks == 8:
                bank_span = 2560 if top_k == 2048 else (1152 if top_k == 1024 else 1024)
            else:
                h32_k2048_span_env = int(
                    os.environ.get("FLASHINFER_RATCHET_H32_K2048_BANK_SPAN", "5120")
                    or "5120"
                )
                if heads == 32 and top_k == 2048 and h32_k2048_span_env > 0:
                    bank_span = ((h32_k2048_span_env + 1) // 2) * 2
                else:
                    bank_span = 4608 if top_k == 2048 else (2304 if top_k == 1024 else 2048)
        else:
            bank_span = ((bank_span + 1) // 2) * 2
        self.bank_span = bank_span
        self.num_banks = num_banks
        self.fp8_splits = fp8_splits

        keys_per_tile_per_bank = 256 // num_banks
        w0_keys = self.wave_ranges[0][1] * 256
        span0 = self.wave_ranges[0][1] * keys_per_tile_per_bank
        cols_filt = 8 + num_banks * bank_span

        # Single-buffer in-place candidate arena (cuts 1M VRAM by ~3x -> 0.52x-0.90x of selective)
        self.buf = torch.empty((m, cols_filt), device=dev, dtype=torch.int64)
        max_dense_w0_keys = self.max_dense_w0_keys
        self.use_w0_dense = (
            not (self.use_jump and self.jump_wave_idx == 0)
            and w0_keys <= max_dense_w0_keys
            and w0_keys <= 2 * cols_filt
        )
        self.w0_dense = self.buf.view(torch.float32) if self.use_w0_dense else None
        if self.use_w0_dense or bank_span >= span0:
            cols0 = cols_filt
            self.buf_0 = self.buf
        else:
            cols0 = 8 + num_banks * span0
            self.buf_0 = torch.empty((m, cols0), device=dev, dtype=torch.int64)

        # Alias K4 scratch onto dead self.buf (zero extra memory!)
        recovery_words = 32 * top_k + 8
        words_per_rec = n * 4 // 8 + recovery_words
        arena = self.buf.view(-1)
        if arena.numel() < qtile * words_per_rec:
            arena = torch.empty((qtile * words_per_rec,), device=dev, dtype=torch.int64)
        self._k4_arena = arena
        self.recovery_rows = min(m, (arena.numel() // words_per_rec // qtile) * qtile)
        dense_words = self.recovery_rows * n * 4 // 8
        self.k4_dense = arena[:dense_words].view(torch.float32).view(self.recovery_rows, n)
        self.k4_candidates = arena[
            dense_words : dense_words + self.recovery_rows * recovery_words
        ].view(self.recovery_rows, recovery_words)
        self.dummy_dense = self.k4_dense

        if is_mxfp4:
            self._build_mxfp4_stages(
                q, k, weights, k_scale, q_scale,
                max_smem_tiles, cols0, cols_filt, sms, use_relu_trick, prepare_sf,
            )
        else:
            self._build_fp8_stages(
                q, k, weights, k_scale,
                max_smem_tiles, cols0, cols_filt, sms, use_relu_trick,
            )

        if self.sort and not self.deterministic:
            from .deterministic import compile_output_sort

            words = (n + 8191) // 8192 if n <= 65536 else 0
            sort_fn = compile_output_sort(self.top_k, words)
            self.stages.append(
                ("sort", KernelLaunch(sort_fn, testing.JitArguments(self.output), self.output))
            )

        self._owners = (
            self._thresh_storage,
            self.counts_0,
            self.counts_a,
            self.counts_b,
            self.samples,
            self.dummy_queue,
            self.recovery_queue,
            self.recovery_counters,
            self.waves,
            self.buf,
            self.buf_0,
            self._k4_arena,
            self._compact_owners,
        )

    def _build_mxfp4_stages(
        self, q, k, weights, k_scale, q_scale,
        max_smem_tiles, cols0, cols_filt, sms, use_relu_trick, prepare_sf,
    ):
        m, n, dev = self.m, self.n, self.dev
        kb = k.contiguous().view(torch.uint8)
        sfk_raw = k_scale.contiguous().view(torch.int32).reshape(-1)
        self.prepared_sfk = torch.empty_like(sfk_raw) if prepare_sf else sfk_raw
        qb = q.contiguous().view(torch.uint8).reshape(-1, 128, 64).permute(1, 2, 0)
        sfq = q_scale.contiguous().view(torch.int32).reshape(m, 32).reshape(-1, 128).t()
        raw_w_view = weights.contiguous().view(m, 32).reshape(-1, 128).t()
        prepared_w_view = self.prepared_w_flat.view(m, 32).reshape(-1, 128).t()

        gemm_base = (kb, self.prepared_sfk, qb, sfq, prepared_w_view if use_relu_trick else raw_w_view)
        k4_gemm_base = (kb, sfk_raw, qb, sfq, raw_w_view)

        def _sig(args, dynamic=()):
            res = []
            for i, t in enumerate(args):
                sh = (-1, *t.shape[1:]) if i not in (2, 3, 4) else (*t.shape[:-1], -1)
                if i in dynamic:
                    sh = (-1, -1)
                res.append((t.dtype, sh))
            return tuple(res)

        setup_fn = compile_ratchet_setup(32, use_relu_trick, prepare_sf, self.weights_flat.dtype, pdl=self.pdl)
        setup_args = (
            self.weights_flat, self.prepared_w_flat, sfk_raw, self.prepared_sfk,
            self.thresholds, self.counts_0, self.recovery_queue, self.dummy_queue,
        )

        num_banks = self.num_banks
        init_c = 512 // num_banks
        w0_logits = self.w0_dense if self.use_w0_dense else self.dummy_dense
        k2_w0_args = (*gemm_base, w0_logits, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf_0, self.waves[0], m, n)
        k2_w0_fn = _compile_mxfp4_ratchet_k2(
            0, False, max_smem_tiles, cols0, prepare_sf, sms, _sig(k2_w0_args[:-2]),
            use_relu_trick=use_relu_trick, pdl=self.pdl, w0_dense=self.use_w0_dense,
            kv_stages=self.fp4_kv_stages,
            hoist_tiles=self.use_fp4_hoist_tiles,
            fp4_int_mask=self.fp4_int_mask,
            fp4_lean_pipe=self.use_fp4_lean_pipe,
            fp4_qstages2=self.use_fp4_qstages2,
            fp4_static_math=self.use_fp4_static_math,
            fp4_fast_cursor=False,
        )
        k2_filt_fn = _compile_mxfp4_ratchet_k2(
            init_c, True, max_smem_tiles, cols_filt, prepare_sf, sms,
            _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[0])),
            use_relu_trick=use_relu_trick, pdl=self.pdl,
            tile_mult=1,
            resume_cursor=True,
            streaming_store=self.use_fp4_streaming_store,
            sorted_tiles=self.use_fp4_causal_exit,
            kv_stages=self.fp4_kv_stages,
            hoist_tiles=self.use_fp4_hoist_tiles,
            fp4_int_mask=self.fp4_int_mask,
            fp4_lean_pipe=self.use_fp4_lean_pipe,
            fp4_qstages2=self.use_fp4_qstages2,
            fp4_static_math=self.use_fp4_static_math,
            fp4_fast_cursor=self.use_fp4_fast_cursor,
        )
        k2_w2_fn = (
            _compile_mxfp4_ratchet_k2(
                init_c, True, self.w2_max_smem_tiles, cols_filt, prepare_sf, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-2])),
                use_relu_trick=use_relu_trick, pdl=self.pdl,
                tile_mult=self.w2_tile_mult,
                resume_cursor=True,
                streaming_store=self.use_fp4_streaming_store,
                sorted_tiles=self.use_fp4_causal_exit,
                kv_stages=self.fp4_kv_stages,
                hoist_tiles=self.use_fp4_hoist_tiles,
                fp4_int_mask=self.fp4_int_mask,
                fp4_lean_pipe=self.use_fp4_lean_pipe,
                fp4_qstages2=self.use_fp4_qstages2,
                fp4_static_math=self.use_fp4_static_math,
                fp4_fast_cursor=self.use_fp4_fast_cursor,
            )
            if self.w2_tile_mult > 1
            else k2_filt_fn
        )
        k2_final_fn = (
            _compile_mxfp4_ratchet_k2(
                init_c, True, self.final_max_smem_tiles, cols_filt, prepare_sf, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])),
                use_relu_trick=use_relu_trick, pdl=self.pdl,
                tile_mult=self.final_tile_mult,
                resume_cursor=True,
                streaming_store=self.use_fp4_streaming_store,
                sorted_tiles=self.use_fp4_causal_exit,
                kv_stages=self.fp4_kv_stages,
                hoist_tiles=self.use_fp4_hoist_tiles,
                fp4_int_mask=self.fp4_int_mask,
                fp4_lean_pipe=self.use_fp4_lean_pipe,
                fp4_qstages2=self.use_fp4_qstages2,
                fp4_static_math=self.use_fp4_static_math,
                fp4_fast_cursor=self.use_fp4_fast_cursor,
            )
            if self.final_tile_mult > 1
            else k2_filt_fn
        )
        k2_final_resume_fn = (
            _compile_mxfp4_ratchet_k2(
                init_c, True,
                self.final_max_smem_tiles if self.final_tile_mult > 1 else max_smem_tiles,
                cols_filt, prepare_sf, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])),
                use_relu_trick=use_relu_trick, pdl=self.pdl,
                tile_mult=self.final_tile_mult,
                resume_cursor=True,
                streaming_store=self.use_fp4_streaming_store,
                sorted_tiles=self.use_fp4_causal_exit,
                kv_stages=self.fp4_kv_stages,
                hoist_tiles=self.use_fp4_hoist_tiles,
                fp4_int_mask=self.fp4_int_mask,
                fp4_lean_pipe=self.use_fp4_lean_pipe,
                fp4_qstages2=self.use_fp4_qstages2,
                fp4_static_math=self.use_fp4_static_math,
                fp4_fast_cursor=False,
            )
            if len(self.final_wave_chunks) > 1
            else None
        )

        seed_fast = True
        seed_cache12 = True
        seed_mb = 0
        w0_jump = 0 in self.jump_cfgs
        w0_j_rcfg, w0_j_ccfg = self.jump_cfgs.get(0, (0, 0))
        if self.use_w0_dense:
            w0k3_fast = True
            w0k3_mb = 0
            k3_w0_fn = compile_ratchet_dense_w0_selector(
                512,
                num_banks,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                fast_w0k3=w0k3_fast,
                min_blocks_override=w0k3_mb,
                enable_jump=w0_jump,
                jump_cert_mode=self.w0_jump_cert,
                max_keys=self.max_dense_w0_keys,
                k3_zoom=self.use_k3_zoom and (self.max_dense_w0_keys > 8192),
            )
            k3_w0_fb_fn = compile_ratchet_dense_w0_fallback(
                512,
                num_banks,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                max_keys=self.max_dense_w0_keys,
            )
            k3_w0_fb_args = (self.w0_dense, self.waves[0], self.starts, self.ends, self.buf, self.thresholds, self.samples, self.dummy_queue, self.counts_a)
            k3_w0_args = (*k3_w0_fb_args, cutlass.Int32(w0_j_rcfg), cutlass.Int32(w0_j_ccfg))
        else:
            k3_w0_fn = compile_ratchet_seed_selector(
                512,
                num_banks,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=False,
                enable_jump=w0_jump,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            k3_w0_fb_fn = None
            k3_w0_fb_args = None
            k3_w0_args = (
                self.buf_0,
                self.counts_0,
                self.starts,
                self.ends,
                self.buf,
                self.thresholds,
                self.samples,
                self.dummy_queue,
                self.counts_a,
                cutlass.Int32(w0_j_rcfg),
                cutlass.Int32(w0_j_ccfg),
                cutlass.Int32(self.wave_ranges[0][1]),
            )
        k3_merge_fn = compile_ratchet_seed_selector(
            512,
            num_banks,
            4,
            pdl=self.pdl,
            deterministic=self.deterministic,
            has_prior_bounds=True,
            enable_jump=False,
            prev_wave_jumped=False,
            seed_fast=seed_fast,
            cache12=seed_cache12,
            min_blocks_override=seed_mb,
            tail_unroll4=self.use_seed_tail4,
            jump_cert_mode=self.seed_jump_cert,
            k3_zoom=self.use_k3_zoom,
        )
        need_merge_prev = any(
            (wi not in self.jump_cfgs) and ((wi - 1) in self.jump_cfgs)
            for wi in range(1, len(self.waves) - 1)
        )
        k3_merge_prev_fn = (
            compile_ratchet_seed_selector(
                512,
                num_banks,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=False,
                prev_wave_jumped=True,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            if need_merge_prev
            else k3_merge_fn
        )
        k3_jump_fn = (
            compile_ratchet_seed_selector(
                512,
                num_banks,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=True,
                prev_wave_jumped=False,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            if (self.use_jump and self.jump_wave_idx > 0)
            else k3_merge_fn
        )
        k3_jump_prev_fn = (
            compile_ratchet_seed_selector(
                512,
                num_banks,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=True,
                prev_wave_jumped=True,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            if len(self.jump_cfgs) > 1
            else k3_jump_fn
        )

        final_counts = self.counts_a if ((len(self.waves) - 1) % 2 == 1) else self.counts_b
        sel_args = (self.buf, final_counts, self.starts, self.ends, self.output, self.thresholds, self.samples, self.recovery_queue)
        if self.deterministic:
            from .deterministic import CandidateSelector
            from .sparse.compile import compile_call

            k3_final_fn = compile_call(
                CandidateSelector,
                sel_args,
                512,
                ((n + 8191) // 8192) * 8192,
                4,
                num_banks,
                cutlass.Float32,
                False,
                self.pdl,
                False,
                sort=self.sort,
            )
        else:
            sel_sig = tuple((t.dtype, t.ndim) for t in sel_args)
            if num_banks == 8:
                k3_final_fn = compile_mxfp4_final_selector(
                    512,
                    cutlass.Float32,
                    15,
                    sel_sig,
                    qblock=4,
                    precounted=True,
                    wide_cache=True,
                    candidate_cols=cols_filt,
                    offsets32=(self.buf.numel() < 2**31),
                    compact=True,
                    pdl=self.pdl,
                )
            else:
                k3_final_fn = compile_fp8_final_selector(
                    512,
                    cutlass.Float32,
                    15,
                    sel_sig,
                    qblock=4,
                    precounted=True,
                    wide_cache=True,
                    compact=True,
                    pdl=self.pdl,
                    candidate_cols=cols_filt,
                )
        k4_tensors = (*k4_gemm_base, self.k4_dense, self.starts, self.ends, self._thresh_storage, final_counts, self.k4_candidates, self.output, self.recovery_counters, self.recovery_queue, self.samples)
        tuning = tuple(sorted(dict(max_w_in_reg=32, num_epi_subtiles=1, math_registers=208, store_registers=88).items()))
        k4_fn = compile_recovery_k4(
            "mxfp4", "recover", 512, cols_filt, False, cutlass.Float32,
            min(sms // 8, self.recovery_rows // 4) * 8, 8, 512,
            _sig(k4_tensors, dynamic=(5, 10)), use_relu_trick, tuning,
            heads=32, glm_mid_idle=False, glm_short_recovery=(n < 32 * 512), pdl=self.pdl,
            native_bf16=False, native_fp16=False, deterministic=self.deterministic, sort=self.sort,
        )

        compact_ctx = None
        if self.use_smem_compact:
            def compact_stage(fn, *args, **kwargs):
                return KernelLaunch(fn, testing.JitArguments(*args, **kwargs), self.buf)

            from .fp4_compact_gather_filter import compile_fp4_compact_gather_filter
            from .fp4_probe_filter import compile_fp4_probe_filter
            from .fp4_probe_filter_dual import compile_fp4_dual_group_probe_filter
            from .ratchet_phase4a_mxfp4 import (
                alloc_mxfp4_sampled_planes,
                alloc_sf_q_probe,
                build_gate_sample_row_ids,
                check_npos_shortcircuit_mxfp4,
                compute_k_norm_metric_mxfp4,
                eval_w2_online_gate_dual_l_mxfp4,
                fit_geom_mean_metric_mxfp4_device,
                mxfp4_probe_macro_geometry,
                prepare_q_probe_mxfp4_phase4a,
                select_mxfp4_width,
            )

            q_u8 = q.contiguous().view(torch.uint8).reshape(m, 32, 64)
            q_u8_2d = q_u8.reshape(m * 32, 64)
            sfq_2d = q_scale.contiguous().view(torch.int32).reshape(m, 32)
            sfq_1d = sfq_2d.reshape(m * 32)
            w_2d = weights.contiguous().reshape(m, 32)
            raw_w_flat = weights.contiguous().reshape(-1)
            wf_compact = (
                self.prepared_w_flat
                if use_relu_trick
                else (raw_w_flat if raw_w_flat.dtype == torch.float32 else raw_w_flat.float())
            )

            prim_slots = int(os.environ.get("FLASHINFER_RATCHET_MXFP4_SLOTS", "24") or "24")
            if prim_slots not in (16, 20, 24):
                raise ValueError(f"Unsupported FLASHINFER_RATCHET_MXFP4_SLOTS={prim_slots}")
            wide_slots_default = 0
            wide_slots = int(
                os.environ.get("FLASHINFER_RATCHET_MXFP4_WIDE_SLOTS", str(wide_slots_default))
                or str(wide_slots_default)
            )
            if wide_slots not in (0, 16, 20, 24) or wide_slots == prim_slots:
                wide_slots = 0

            # MXFP4 default metric: "euclid" (at S=24, 22 raw positive heads cover ~96% of positive mass on
            # DS-V4.1-Flash, so arith_guard dominates pos_err and Euclid gives BOTH lower survival (0.8%-1.5%!)
            # AND 0.00ms metric_fit + 0.068ms k_norm + ~0.35ms prep! Override via FLASHINFER_RATCHET_MXFP4_METRIC.)
            phase4a_metric = (
                os.environ.get("FLASHINFER_RATCHET_MXFP4_METRIC", "euclid")
                .strip()
                .lower()
            )
            is_mx_euclid = phase4a_metric == "euclid"
            # On 4-wave 1M contexts (w0=32 -> W0..W2 = 816 prefix tiles, W3 = 3280 tiles = 80.1% of N),
            # W3-only compaction uses all 816 prefix tiles for a ~0.9% survival probe AND enables the
            # conditional CUDA Graph node! Compact W_{last-1}+W_{last} only when >= 5 waves.
            compact_w2 = (
                len(self.waves) >= 5
                and self.wave_ranges[-2][1] >= 512
                and os.environ.get("FLASHINFER_RATCHET_MXFP4_COMPACT_W2", "1") != "0"
            )
            force_mode = int(os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", "0") or "0")
            if force_mode > 0:
                npos_max_frac = 1.01
                bypass_thresh = 100.0
            elif force_mode < 0:
                npos_max_frac = -1.0
                bypass_thresh = -1.0
            else:
                npos_max_frac = float(os.environ.get("FLASHINFER_RATCHET_MXFP4_NPOS_MAX", "0.90"))
                bypass_thresh = float(
                    os.environ.get("FLASHINFER_RATCHET_MXFP4_BYPASS_THRESH", "0.96")
                )

            # Always physical-tile-sort the compact final wave for L2 row-buffer locality; keep single unchunked
            # launch up to 4096 tiles (1M context) to eliminate 2nd Probe/Gather/zero_surv launch & L2 thrash!
            last_tiles_n = int(self.waves[-1].shape[1])
            default_mx_chunks = 2 if last_tiles_n > 4096 else 1
            mx_chunks_n = int(
                os.environ.get("FLASHINFER_RATCHET_MXFP4_W3_CHUNKS", str(default_mx_chunks))
                or str(default_mx_chunks)
            )
            physical_tiles = self.waves[-1].sort(dim=1).values.contiguous()
            if mx_chunks_n >= 2:
                final_chunks = [
                    part.clone(memory_format=torch.contiguous_format)
                    for part in physical_tiles.tensor_split(min(mx_chunks_n, last_tiles_n), dim=1)
                    if part.shape[1]
                ]
            else:
                final_chunks = [physical_tiles]

            w2_wi = len(self.waves) - 2
            w2_sorted_tiles = self.waves[w2_wi].sort(dim=1).values.contiguous()
            w2_tiles_256 = self.waves[w2_wi].reshape(-1).contiguous()
            # Estimate W_{last-1} survival on 8 stratified out-of-sample tiles of W_{last-1}
            # using the prefix probe rather than in-sample prefix tiles!
            w1_tiles_256 = w2_tiles_256
            max_compact_tiles = max(
                max(int(ch.shape[1]) for ch in final_chunks),
                int(self.waves[w2_wi].shape[1]) if compact_w2 else 0,
            )
            compact_smem_tiles = ((max_compact_tiles + 31) // 32) * 32

            pre_wave_end = len(self.waves) - (2 if compact_w2 else 1)
            pre_tiles_256 = []
            for p_wi in range(max(1, pre_wave_end)):
                pre_tiles_256.extend(self.waves[p_wi].reshape(-1).cpu().tolist())
            if not pre_tiles_256:
                pre_tiles_256 = [0]
            samp_ids_buf = torch.tensor(
                [min(n - 1, pre_tiles_256[(j * len(pre_tiles_256)) // 32] * 256 + 127) for j in range(32)],
                device=dev,
                dtype=torch.int32,
            )
            n_cal_keys = min(2048, len(pre_tiles_256) * 256)
            metric_key_ids_buf = torch.tensor(
                [
                    min(
                        n - 1,
                        pre_tiles_256[(j * len(pre_tiles_256)) // n_cal_keys] * 256 + ((j * 37 + 13) & 255),
                    )
                    for j in range(n_cal_keys)
                ],
                device=dev,
                dtype=torch.int32,
            )
            metric_row_ids_buf = torch.linspace(
                0, max(0, m - 1), steps=min(128, m), device=dev
            ).long().to(torch.int32)

            # Metric & probe staging buffers
            c_hi_buf = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
            c_lo_buf = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
            cinv_hi_t_buf = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
            cinv_lo_t_buf = torch.empty((128, 128), device=dev, dtype=torch.bfloat16)
            cinv_f32_buf = torch.empty((128, 128), device=dev, dtype=torch.float32)
            metric_meta_buf = torch.zeros((4,), device=dev, dtype=torch.float32)
            eye_buf = torch.eye(128, device=dev, dtype=torch.float32)
            k_norm_buf = torch.empty((n,), device=dev, dtype=torch.float32)

            alloc_slots = max(prim_slots, wide_slots)
            q_probe_alloc = torch.empty((m, alloc_slots, 64), device=dev, dtype=torch.uint8)
            w_probe_alloc = torch.empty((m, alloc_slots), device=dev, dtype=torch.float32)
            q_probe_prim = q_probe_alloc.view(-1)[: m * prim_slots * 64].view(m, prim_slots, 64)
            w_probe_prim = w_probe_alloc.view(-1)[: m * prim_slots].view(m, prim_slots)
            sf_q_probe_prim = alloc_sf_q_probe(m, prim_slots, dev)
            guard_buf = torch.empty((m, 2), device=dev, dtype=torch.float32)
            scratch_buf = torch.empty((m, 4), device=dev, dtype=torch.float32)
            coeff_buf = torch.empty((m, 2, 32), device=dev, dtype=torch.float32)

            d_gate_mode = torch.ones((1,), device=dev, dtype=torch.int32)
            d_gate_w2 = torch.zeros((1,), device=dev, dtype=torch.int32)
            d_gate_w2_l1 = torch.zeros((1,), device=dev, dtype=torch.int32)
            d_gate_w2_l2 = torch.zeros((1,), device=dev, dtype=torch.int32)
            d_gate_w3_l1 = torch.zeros((1,), device=dev, dtype=torch.int32)
            d_gate_w3_l2 = torch.zeros((1,), device=dev, dtype=torch.int32)
            d_gate_stats = torch.zeros((4,), device=dev, dtype=torch.int32)
            d_gate_w2_stats = torch.zeros((4,), device=dev, dtype=torch.int32)
            tmp_stats_l1 = torch.zeros((4,), device=dev, dtype=torch.int32)
            tmp_stats_l2 = torch.zeros((4,), device=dev, dtype=torch.int32)
            d_gate_f32 = self._thresh_storage[self._dense_gate_offset : self._dense_gate_offset + 1]
            d_gate_w2_f32 = self._thresh_storage[self._dense_gate_w2_offset : self._dense_gate_w2_offset + 1]

            # Survivor staging buffers (splits=3 -> 12 zero-atomic banks)
            prim_bqm, prim_sgm, _, _, _ = mxfp4_probe_macro_geometry(prim_slots)
            num_sg = (m + 3) // 4
            num_sg_pad = max(num_sg, ((m + prim_bqm - 1) // prim_bqm) * prim_sgm)
            if wide_slots > 0:
                wide_bqm, wide_sgm, _, _, _ = mxfp4_probe_macro_geometry(wide_slots)
                num_sg_pad = max(num_sg_pad, ((m + wide_bqm - 1) // wide_bqm) * wide_sgm)

            use_dual_probe = (
                os.environ.get("FLASHINFER_RATCHET_MXFP4_DUAL_GROUP", "1").strip().lower()
                not in ("0", "false", "off", "no")
            )
            if use_dual_probe:
                probe_splits = 2  # Dual-group: Group 0 -> banks 0..3, Group 1 -> banks 4..7 (8 banks total!)
                num_surv_banks = 8
            else:
                num_macro_min = (m + max(prim_bqm, 12) - 1) // max(prim_bqm, 12)
                probe_splits = 3 if num_macro_min >= 8 else (2 if num_macro_min >= 4 else 1)
                splits_ov = int(os.environ.get("FLASHINFER_RATCHET_PROBE_SPLITS", "0") or "0")
                if splits_ov in (1, 2, 3):
                    probe_splits = splits_ov
                num_surv_banks = 4 * probe_splits
            max_chunk_keys = max_compact_tiles * 256
            bank_align = num_surv_banks * 128
            cap_frac = 35
            surv_cap = max(
                bank_align,
                min(
                    ((max_chunk_keys * cap_frac // 100 + bank_align - 1) // bank_align) * bank_align,
                    (131072 // bank_align) * bank_align,
                ),
            )
            surv_ids_buf = torch.empty((num_sg_pad, surv_cap), device=dev, dtype=torch.int32)
            gather_counters = torch.zeros((num_sg_pad + 1, 12), device=dev, dtype=torch.int32)
            surv_cnt_buf = gather_counters[:-1]
            next_qb_buf = gather_counters[-1, :1]

            # Real B200 SM100-calibrated MXFP4 two-pass cost model (V5D 0-LDS DualGroup Probe + 8-Bank 2-CTA/SM Gather):
            #   Dense H=32 = 1.00 (3.80 ms/768t); V5D S=24 = 0.72 (2.74 ms/768t = 1.39x faster than Dense!);
            #   8-Bank 2-CTA/SM Gather s2_mult = 4.50; Pure-Euclid fixed (knorm 0.06 + prep 0.50 + gate 0.16) = 0.72 ms.
            #   Activates automatically on L20 (7/7 -> 1.11x-1.15x!) and L14 (2/2 -> 1.11x-1.13x!),
            #   while cleanly bypassing L8 & L2 (p_hat >= 3.08% > 2.78% cutoff) with zero regressions!
            s1_costs = {16: 0.60, 20: 0.67, 24: 0.72}
            covered_tiles = last_tiles_n + (int(self.waves[w2_wi].shape[1]) if compact_w2 else 0)
            dense_cov_ms = max(1.0, (covered_tiles / 768.0) * 3.80 * (m / 8192.0))
            fixed_ovh_ms = 0.72 if is_mx_euclid else 1.50
            fixed_ovh_frac = fixed_ovh_ms / dense_cov_ms
            prim_s1_cost = s1_costs[prim_slots] + fixed_ovh_frac
            mx_s2_mult = float(os.environ.get("FLASHINFER_RATCHET_MXFP4_S2_MULT", "4.50"))
            gate_margin = 0.02

            gate_sample_groups = 16 if m >= 64 else max(1, m // 4)
            gate_sample_tiles = 8
            gate_row_ids_buf = build_gate_sample_row_ids(
                m, group_size=4, num_sample_groups=gate_sample_groups, device=dev
            )
            gate_partials = torch.empty(
                (2, gate_sample_groups, 2 * gate_sample_tiles, 2), device=dev, dtype=torch.int32
            )
            prim_planes = alloc_mxfp4_sampled_planes(
                int(gate_row_ids_buf.numel()), prim_slots, dev, heads=32
            )

            # Compile SM100 Pass-1 Probe (640-thread Dual-Group FP16x2 by default), Pass-2 Compact Gather, & Fallbacks
            if use_dual_probe:
                k2_probe_l1_fn = compile_fp4_dual_group_probe_filter(
                    probe_slots=prim_slots, num_neg_dirs=1, max_smem_tiles=compact_smem_tiles,
                    sms=sms, use_relu_trick=use_relu_trick,
                    remove_online_sf_transpose=prepare_sf, pdl=self.pdl,
                )
                k2_probe_l2_fn = compile_fp4_dual_group_probe_filter(
                    probe_slots=prim_slots, num_neg_dirs=2, max_smem_tiles=compact_smem_tiles,
                    sms=sms, use_relu_trick=use_relu_trick,
                    remove_online_sf_transpose=prepare_sf, pdl=self.pdl,
                )
            else:
                k2_probe_l1_fn = compile_fp4_probe_filter(
                    probe_slots=prim_slots, num_neg_dirs=1, max_smem_tiles=compact_smem_tiles,
                    sms=sms, splits=probe_splits, use_relu_trick=use_relu_trick,
                    remove_online_sf_transpose=prepare_sf, pdl=self.pdl, tile_mult=1,
                )
                k2_probe_l2_fn = compile_fp4_probe_filter(
                    probe_slots=prim_slots, num_neg_dirs=2, max_smem_tiles=compact_smem_tiles,
                    sms=sms, splits=probe_splits, use_relu_trick=use_relu_trick,
                    remove_online_sf_transpose=prepare_sf, pdl=self.pdl, tile_mult=1,
                )
            k2_gather_fn = compile_fp4_compact_gather_filter(
                init_cursor=init_c, strict_gt=True, max_smem_tiles=compact_smem_tiles,
                cand_cols=cols_filt, sms=sms, num_surv_banks=num_surv_banks,
                use_relu_trick=use_relu_trick, weights_prepared=use_relu_trick,
                pdl=self.pdl, tile_mult=1, resume_cursor=True, num_banks=num_banks, output_splits=1,
            )
            k2_gather_resume_fn = k2_gather_fn if len(final_chunks) > 1 else None
            k2_dense_fb_fn = _compile_mxfp4_ratchet_k2(
                init_c, True, max_smem_tiles, cols_filt, prepare_sf, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])),
                use_relu_trick=use_relu_trick, pdl=self.pdl,
                dense_gate_offset=self._dense_gate_offset,
                tile_mult=1,
                resume_cursor=True,
                streaming_store=self.use_fp4_streaming_store,
                sorted_tiles=self.use_fp4_causal_exit,
                kv_stages=self.fp4_kv_stages,
                hoist_tiles=self.use_fp4_hoist_tiles,
                fp4_int_mask=self.fp4_int_mask,
                fp4_lean_pipe=self.use_fp4_lean_pipe,
                fp4_qstages2=self.use_fp4_qstages2,
                fp4_static_math=self.use_fp4_static_math,
                fp4_fast_cursor=self.use_fp4_fast_cursor,
            )
            k2_w2_dense_fb_fn = (
                _compile_mxfp4_ratchet_k2(
                    init_c, True, max_smem_tiles, cols_filt, prepare_sf, sms,
                    _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[w2_wi])),
                    use_relu_trick=use_relu_trick, pdl=self.pdl,
                    dense_gate_offset=self._dense_gate_w2_offset,
                    tile_mult=1,
                    resume_cursor=True,
                    streaming_store=self.use_fp4_streaming_store,
                    sorted_tiles=self.use_fp4_causal_exit,
                    kv_stages=self.fp4_kv_stages,
                    hoist_tiles=self.use_fp4_hoist_tiles,
                    fp4_int_mask=self.fp4_int_mask,
                    fp4_lean_pipe=self.use_fp4_lean_pipe,
                    fp4_qstages2=self.use_fp4_qstages2,
                    fp4_static_math=self.use_fp4_static_math,
                    fp4_fast_cursor=self.use_fp4_fast_cursor,
                )
                if compact_w2
                else None
            )

            # Optional Wide Arm (S=24 alongside primary S=20 for high-n_pos DS-V4.1-Flash!)
            wide = None
            wide_owners = ()
            if wide_slots > 0 and force_mode == 0:
                q_probe_wide = q_probe_alloc.view(-1)[: m * wide_slots * 64].view(m, wide_slots, 64)
                w_probe_wide = w_probe_alloc.view(-1)[: m * wide_slots].view(m, wide_slots)
                sf_q_probe_wide = alloc_sf_q_probe(m, wide_slots, dev)
                wide_mode = torch.zeros((1,), device=dev, dtype=torch.int32)
                wide_l1 = torch.zeros((1,), device=dev, dtype=torch.int32)
                wide_l2 = torch.zeros((1,), device=dev, dtype=torch.int32)
                wide_stats = torch.zeros((4,), device=dev, dtype=torch.int32)
                wide_w2_mode = torch.zeros((1,), device=dev, dtype=torch.int32)
                wide_w2_l1 = torch.zeros((1,), device=dev, dtype=torch.int32)
                wide_w2_l2 = torch.zeros((1,), device=dev, dtype=torch.int32)
                wide_w2_stats = torch.zeros((4,), device=dev, dtype=torch.int32)
                wide_planes = alloc_mxfp4_sampled_planes(
                    int(gate_row_ids_buf.numel()), wide_slots, dev, heads=32
                )
                if use_dual_probe:
                    wide_probe_l1_fn = compile_fp4_dual_group_probe_filter(
                        probe_slots=wide_slots, num_neg_dirs=1, max_smem_tiles=compact_smem_tiles,
                        sms=sms, use_relu_trick=use_relu_trick,
                        remove_online_sf_transpose=prepare_sf, pdl=self.pdl,
                    )
                    wide_probe_l2_fn = compile_fp4_dual_group_probe_filter(
                        probe_slots=wide_slots, num_neg_dirs=2, max_smem_tiles=compact_smem_tiles,
                        sms=sms, use_relu_trick=use_relu_trick,
                        remove_online_sf_transpose=prepare_sf, pdl=self.pdl,
                    )
                else:
                    wide_probe_l1_fn = compile_fp4_probe_filter(
                        probe_slots=wide_slots, num_neg_dirs=1, max_smem_tiles=compact_smem_tiles,
                        sms=sms, splits=probe_splits, use_relu_trick=use_relu_trick,
                        remove_online_sf_transpose=prepare_sf, pdl=self.pdl, tile_mult=1,
                    )
                    wide_probe_l2_fn = compile_fp4_probe_filter(
                        probe_slots=wide_slots, num_neg_dirs=2, max_smem_tiles=compact_smem_tiles,
                        sms=sms, splits=probe_splits, use_relu_trick=use_relu_trick,
                        remove_online_sf_transpose=prepare_sf, pdl=self.pdl, tile_mult=1,
                    )
                wide_s1_cost = s1_costs[wide_slots] + fixed_ovh_frac
                wide_owners = (
                    q_probe_wide, w_probe_wide, sf_q_probe_wide,
                    wide_mode, wide_l1, wide_l2, wide_stats,
                    wide_w2_mode, wide_w2_l1, wide_w2_l2, wide_w2_stats,
                    *wide_planes,
                )
                wide = dict(
                    slots=wide_slots,
                    s1_cost=wide_s1_cost,
                    mode=wide_mode, l1=wide_l1, l2=wide_l2, stats=wide_stats,
                    w2_mode=wide_w2_mode, w2_l1=wide_w2_l1, w2_l2=wide_w2_l2, w2_stats=wide_w2_stats,
                    probe_base=(
                        kb, self.prepared_sfk, k_norm_buf,
                        q_probe_wide.reshape(m * wide_slots, 64),
                        sf_q_probe_wide,
                        w_probe_wide.reshape(m * wide_slots),
                        guard_buf,
                    ),
                    probe_l1_fn=wide_probe_l1_fn,
                    probe_l2_fn=wide_probe_l2_fn,
                    w1_check=compact_stage(
                        eval_w2_online_gate_dual_l_mxfp4,
                        q_u8, sfq_2d, w_2d, self.thresholds, self.starts, self.ends,
                        kb, sfk_raw, k_norm_buf, samp_ids_buf, gate_row_ids_buf, w1_tiles_256,
                        q_probe_wide, sf_q_probe_wide, w_probe_wide, guard_buf, scratch_buf, coeff_buf,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        d_gate_mode, wide_w2_l1, wide_w2_l2, wide_w2_mode, wide_w2_stats,
                        tmp_stats_l1, tmp_stats_l2,
                        num_slots=wide_slots, heads=32, group_size=4,
                        num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                        count_partials=gate_partials, use_relu_trick=use_relu_trick,
                        margin=gate_margin, bypass_thresh=bypass_thresh,
                        s1_cost_l1=wide_s1_cost, s1_cost_l2=wide_s1_cost, s2_mult=mx_s2_mult,
                        sampled_planes=wide_planes, is_euclid=is_mx_euclid,
                    ),
                    w1_choose=compact_stage(
                        select_mxfp4_width,
                        d_gate_w2, d_gate_w2_l1, d_gate_w2_l2, d_gate_w2_stats,
                        wide_w2_mode, wide_w2_l1, wide_w2_l2, wide_w2_stats,
                        f32_mode=d_gate_w2_f32,
                        prim_cost=prim_s1_cost, wide_cost=wide_s1_cost, s2_cost=mx_s2_mult,
                    ),
                    w1_prep=compact_stage(
                        prepare_q_probe_mxfp4_phase4a,
                        q_u8, sfq_2d, w_2d, self.thresholds, kb, sfk_raw, samp_ids_buf, wide_w2_l1,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        alternate_l2_gate=wide_w2_l2, num_slots=wide_slots, num_neg_dirs=1,
                        use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_wide, sf_q_probe_out=sf_q_probe_wide,
                        w_probe_out=w_probe_wide, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf, is_euclid=is_mx_euclid,
                    ),
                    w2_check=compact_stage(
                        eval_w2_online_gate_dual_l_mxfp4,
                        q_u8, sfq_2d, w_2d, self.thresholds, self.starts, self.ends,
                        kb, sfk_raw, k_norm_buf, samp_ids_buf, gate_row_ids_buf, w2_tiles_256,
                        q_probe_wide, sf_q_probe_wide, w_probe_wide, guard_buf, scratch_buf, coeff_buf,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        d_gate_mode, wide_l1, wide_l2, wide_mode, wide_stats,
                        tmp_stats_l1, tmp_stats_l2,
                        num_slots=wide_slots, heads=32, group_size=4,
                        num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                        count_partials=gate_partials, use_relu_trick=use_relu_trick,
                        margin=gate_margin, bypass_thresh=bypass_thresh,
                        s1_cost_l1=wide_s1_cost, s1_cost_l2=wide_s1_cost, s2_mult=mx_s2_mult,
                        sampled_planes=wide_planes,
                        inherit_any=(d_gate_w2 if compact_w2 else None),
                        inherit_l1=(wide_w2_l1 if compact_w2 else None),
                        inherit_l2=(wide_w2_l2 if compact_w2 else None),
                        inherit_stats=(d_gate_w2_stats if compact_w2 else None),
                        is_euclid=is_mx_euclid,
                    ),
                    w2_choose=compact_stage(
                        select_mxfp4_width,
                        d_gate_mode, d_gate_w3_l1, d_gate_w3_l2, d_gate_stats,
                        wide_mode, wide_l1, wide_l2, wide_stats,
                        f32_mode=d_gate_f32,
                        w2_mode=(d_gate_w2 if compact_w2 else None),
                        prim_cost=prim_s1_cost, wide_cost=wide_s1_cost, s2_cost=mx_s2_mult,
                    ),
                    w2_prep=compact_stage(
                        prepare_q_probe_mxfp4_phase4a,
                        q_u8, sfq_2d, w_2d, self.thresholds, kb, sfk_raw, samp_ids_buf, wide_l1,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        alternate_l2_gate=wide_l2, num_slots=wide_slots, num_neg_dirs=1,
                        use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_wide, sf_q_probe_out=sf_q_probe_wide,
                        w_probe_out=w_probe_wide, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                        skip_if_gate_nonzero=(d_gate_w2 if compact_w2 else None),
                        is_euclid=is_mx_euclid,
                    ),
                )

            self._compact_d_gate_mode = d_gate_mode
            self._compact_d_gate_stats = d_gate_stats
            self._compact_d_gate_w2 = d_gate_w2
            self._compact_d_gate_w2_stats = d_gate_w2_stats
            self._compact_d_gate_w3_l1 = d_gate_w3_l1
            self._compact_d_gate_w3_l2 = d_gate_w3_l2
            self._compact_surv_cnt = surv_cnt_buf
            self._compact_bank_cap = surv_cap // num_surv_banks
            self._compact_num_banks = num_surv_banks
            self._compact_w2_enabled = compact_w2
            self._compact_dual_l = True
            self._compact_phase4a = True
            self._compact_final_chunks = final_chunks
            self._compact_owners = (
                q_u8, q_u8_2d, sfq_2d, sfq_1d, w_2d, wf_compact,
                samp_ids_buf, metric_key_ids_buf, metric_row_ids_buf,
                c_hi_buf, c_lo_buf, cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf, eye_buf,
                k_norm_buf, q_probe_alloc, w_probe_alloc, sf_q_probe_prim,
                guard_buf, scratch_buf, coeff_buf,
                d_gate_mode, d_gate_w2, d_gate_w2_l1, d_gate_w2_l2, d_gate_w3_l1, d_gate_w3_l2,
                d_gate_stats, d_gate_w2_stats, tmp_stats_l1, tmp_stats_l2,
                gate_row_ids_buf, gate_partials, *prim_planes,
                surv_ids_buf, gather_counters, surv_cnt_buf, next_qb_buf,
                w1_tiles_256, w2_tiles_256, w2_sorted_tiles, *final_chunks, *wide_owners,
            )

            compact_ctx = dict(
                compact_w2=compact_w2,
                defer_k_norm=bool(is_mx_euclid and not compact_w2),
                w2_sorted_tiles=w2_sorted_tiles,
                final_chunks=final_chunks,
                wide=wide,
                run_npos=compact_stage(
                    check_npos_shortcircuit_mxfp4,
                    w_2d, d_gate_mode, d_gate_stats, num_slots=prim_slots, max_pos_frac=npos_max_frac, heads=32,
                ),
                run_metric_fit=(
                    None
                    if is_mx_euclid
                    else compact_stage(
                        fit_geom_mean_metric_mxfp4_device,
                        kb, sfk_raw, q_u8, sfq_2d, w_2d, metric_key_ids_buf, metric_row_ids_buf,
                        m_raw_ref=20, mode=phase4a_metric,
                        c_hi_out=c_hi_buf, c_lo_out=c_lo_buf,
                        cinv_hi_t_out=cinv_hi_t_buf, cinv_lo_t_out=cinv_lo_t_buf,
                        cinv_f32_out=cinv_f32_buf, metric_meta_out=metric_meta_buf,
                        eye_buf=eye_buf,
                    )
                ),
                run_k_norm=compact_stage(
                    compute_k_norm_metric_mxfp4,
                    kb, sfk_raw, c_hi_buf, c_lo_buf, metric_meta_buf,
                    k_norm_out=k_norm_buf, gate=d_gate_mode, is_euclid=is_mx_euclid,
                ),
                run_w1_dual_gate=compact_stage(
                    eval_w2_online_gate_dual_l_mxfp4,
                    q_u8, sfq_2d, w_2d, self.thresholds, self.starts, self.ends,
                    kb, sfk_raw, k_norm_buf, samp_ids_buf, gate_row_ids_buf, w1_tiles_256,
                    q_probe_prim, sf_q_probe_prim, w_probe_prim, guard_buf, scratch_buf, coeff_buf,
                    cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                    d_gate_mode, d_gate_w2_l1, d_gate_w2_l2, d_gate_w2, d_gate_w2_stats,
                    tmp_stats_l1, tmp_stats_l2,
                    num_slots=prim_slots, heads=32, group_size=4,
                    num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                    count_partials=gate_partials, use_relu_trick=use_relu_trick,
                    margin=gate_margin, bypass_thresh=bypass_thresh,
                    s1_cost_l1=prim_s1_cost, s1_cost_l2=prim_s1_cost, s2_mult=mx_s2_mult,
                    gate_f32_out=d_gate_w2_f32, sampled_planes=prim_planes, is_euclid=is_mx_euclid,
                ),
                run_w2_dual_gate=compact_stage(
                    eval_w2_online_gate_dual_l_mxfp4,
                    q_u8, sfq_2d, w_2d, self.thresholds, self.starts, self.ends,
                    kb, sfk_raw, k_norm_buf, samp_ids_buf, gate_row_ids_buf, w2_tiles_256,
                    q_probe_prim, sf_q_probe_prim, w_probe_prim, guard_buf, scratch_buf, coeff_buf,
                    cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                    d_gate_mode, d_gate_w3_l1, d_gate_w3_l2, d_gate_mode, d_gate_stats,
                    tmp_stats_l1, tmp_stats_l2,
                    num_slots=prim_slots, heads=32, group_size=4,
                    num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                    count_partials=gate_partials, use_relu_trick=use_relu_trick,
                    margin=gate_margin, bypass_thresh=bypass_thresh,
                    s1_cost_l1=prim_s1_cost, s1_cost_l2=prim_s1_cost, s2_mult=mx_s2_mult,
                    gate_f32_out=d_gate_f32, sampled_planes=prim_planes,
                    inherit_any=(d_gate_w2 if compact_w2 else None),
                    inherit_l1=(d_gate_w2_l1 if compact_w2 else None),
                    inherit_l2=(d_gate_w2_l2 if compact_w2 else None),
                    inherit_stats=(d_gate_w2_stats if compact_w2 else None),
                    is_euclid=is_mx_euclid,
                ),
                run_prep_w2_full_dual=compact_stage(
                    prepare_q_probe_mxfp4_phase4a,
                    q_u8, sfq_2d, w_2d, self.thresholds, kb, sfk_raw, samp_ids_buf, d_gate_w2_l1,
                    cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                    alternate_l2_gate=d_gate_w2_l2, num_slots=prim_slots, num_neg_dirs=1,
                    use_relu_trick=use_relu_trick,
                    q_probe_out=q_probe_prim, sf_q_probe_out=sf_q_probe_prim,
                    w_probe_out=w_probe_prim, guard_out=guard_buf,
                    scratch_out=scratch_buf, coeff_out=coeff_buf, is_euclid=is_mx_euclid,
                ),
                run_prep_w3_full_dual=compact_stage(
                    prepare_q_probe_mxfp4_phase4a,
                    q_u8, sfq_2d, w_2d, self.thresholds, kb, sfk_raw, samp_ids_buf, d_gate_w3_l1,
                    cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                    alternate_l2_gate=d_gate_w3_l2, num_slots=prim_slots, num_neg_dirs=1,
                    use_relu_trick=use_relu_trick,
                    q_probe_out=q_probe_prim, sf_q_probe_out=sf_q_probe_prim,
                    w_probe_out=w_probe_prim, guard_out=guard_buf,
                    scratch_out=scratch_buf, coeff_out=coeff_buf,
                    skip_if_gate_nonzero=(d_gate_w2 if compact_w2 else None),
                    is_euclid=is_mx_euclid,
                ),
                run_zero_surv=compact_stage(torch.Tensor.zero_, gather_counters),
                probe_base=(
                    kb, self.prepared_sfk, k_norm_buf,
                    q_probe_prim.reshape(m * prim_slots, 64),
                    sf_q_probe_prim,
                    w_probe_prim.reshape(m * prim_slots),
                    guard_buf,
                ),
                gather_base=(kb, sfk_raw, q_u8_2d, sfq_1d, wf_compact),
                surv_ids=surv_ids_buf,
                surv_cnt=surv_cnt_buf,
                next_qb=next_qb_buf,
                d_gate_mode=d_gate_mode,
                d_gate_w2=d_gate_w2,
                d_gate_w2_l1=d_gate_w2_l1,
                d_gate_w2_l2=d_gate_w2_l2,
                d_gate_w3_l1=d_gate_w3_l1,
                d_gate_w3_l2=d_gate_w3_l2,
                k2_probe_l1_fn=k2_probe_l1_fn,
                k2_probe_l2_fn=k2_probe_l2_fn,
                k2_gather_fn=k2_gather_fn,
                k2_gather_resume_fn=k2_gather_resume_fn,
                k2_dense_fb_fn=k2_dense_fb_fn,
                k2_w2_dense_fb_fn=k2_w2_dense_fb_fn,
            )

        self.stages = [
            ("setup", KernelLaunch(setup_fn, testing.JitArguments(*setup_args), self.thresholds)),
        ]
        if compact_ctx is not None:
            self.stages.append(("npos_gate", compact_ctx["run_npos"]))
            if compact_ctx["run_metric_fit"] is not None:
                self.stages.append(("metric_fit", compact_ctx["run_metric_fit"]))
            if not compact_ctx["defer_k_norm"]:
                self.stages.append(("k_norm", compact_ctx["run_k_norm"]))
        self.stages.extend([
            ("W0_K2", KernelLaunch(k2_w0_fn, testing.JitArguments(*k2_w0_args), self.buf_0)),
            ("W0_K3", KernelLaunch(k3_w0_fn, testing.JitArguments(*k3_w0_args), self.buf)),
        ])
        if k3_w0_fb_fn is not None:
            self.stages.append(
                ("W0_K3_fb", KernelLaunch(k3_w0_fb_fn, testing.JitArguments(*k3_w0_fb_args), self.buf))
            )
        cc, nc = self.counts_a, self.counts_b
        for wi in range(1, len(self.waves)):
            wt = self.waves[wi]
            use_st_k2 = wi >= self.supertile_from_wave
            is_last = wi == len(self.waves) - 1
            is_prev_w2 = (
                compact_ctx is not None
                and compact_ctx["compact_w2"]
                and (wi == len(self.waves) - 2)
            )
            if is_prev_w2:
                wt_s = compact_ctx["w2_sorted_tiles"]
                wide = compact_ctx["wide"]
                if wide is not None:
                    self.stages.append(("w1_gate_wide", wide["w1_check"]))
                self.stages.append(("w1_gate", compact_ctx["run_w1_dual_gate"]))
                if wide is not None:
                    self.stages.append(("select_probe_width_mxfp4_w2", wide["w1_choose"]))
                    self.stages.append(("q_probe_prep_w2_wide", wide["w1_prep"]))
                self.stages.append(("q_probe_prep_w2_full_dual", compact_ctx["run_prep_w2_full_dual"]))
                self.stages.append((f"W{wi}_K2_zero", compact_ctx["run_zero_surv"]))
                if wide is not None:
                    self.stages.append((
                        f"W{wi}_K2_probe_wide_l1",
                        KernelLaunch(
                            wide["probe_l1_fn"],
                            testing.JitArguments(
                                *wide["probe_base"],
                                self.starts, self.ends, self._thresh_storage, wt_s,
                                compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                wide["w2_l1"], m, n,
                            ),
                            compact_ctx["surv_cnt"],
                        ),
                    ))
                    self.stages.append((
                        f"W{wi}_K2_probe_wide_l2",
                        KernelLaunch(
                            wide["probe_l2_fn"],
                            testing.JitArguments(
                                *wide["probe_base"],
                                self.starts, self.ends, self._thresh_storage, wt_s,
                                compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                wide["w2_l2"], m, n,
                            ),
                            compact_ctx["surv_cnt"],
                        ),
                    ))
                self.stages.append((
                    f"W{wi}_K2_probe_l1",
                    KernelLaunch(
                        compact_ctx["k2_probe_l1_fn"],
                        testing.JitArguments(
                            *compact_ctx["probe_base"],
                            self.starts, self.ends, self._thresh_storage, wt_s,
                            compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                            compact_ctx["d_gate_w2_l1"], m, n,
                        ),
                        compact_ctx["surv_cnt"],
                    ),
                ))
                self.stages.append((
                    f"W{wi}_K2_probe_l2",
                    KernelLaunch(
                        compact_ctx["k2_probe_l2_fn"],
                        testing.JitArguments(
                            *compact_ctx["probe_base"],
                            self.starts, self.ends, self._thresh_storage, wt_s,
                            compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                            compact_ctx["d_gate_w2_l2"], m, n,
                        ),
                        compact_ctx["surv_cnt"],
                    ),
                ))
                self.stages.append((
                    f"W{wi}_K2_gather",
                    KernelLaunch(
                        compact_ctx["k2_gather_fn"],
                        testing.JitArguments(
                            *compact_ctx["gather_base"],
                            self.starts, self.ends, self._thresh_storage, cc, self.buf,
                            wt_s, compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                            compact_ctx["next_qb"], compact_ctx["d_gate_w2"], m, n,
                        ),
                        self.buf,
                    ),
                ))
                self.stages.append((
                    f"W{wi}_K2_dense_fb",
                    KernelLaunch(
                        compact_ctx["k2_w2_dense_fb_fn"],
                        testing.JitArguments(
                            *gemm_base, self.dummy_dense, self.starts, self.ends,
                            self._thresh_storage, cc, self.buf, wt, m, n,
                        ),
                        self.buf,
                    ),
                ))
            elif is_last and compact_ctx is not None:
                wide = compact_ctx["wide"]
                if wide is not None:
                    self.stages.append(("w2_gate_wide", wide["w2_check"]))
                self.stages.append(("w2_gate", compact_ctx["run_w2_dual_gate"]))
                if wide is not None:
                    self.stages.append(("select_probe_width_mxfp4", wide["w2_choose"]))
                    if compact_ctx["defer_k_norm"]:
                        self.stages.append(("k_norm", compact_ctx["run_k_norm"]))
                    self.stages.append(("q_probe_prep_wide", wide["w2_prep"]))
                elif compact_ctx["defer_k_norm"]:
                    self.stages.append(("k_norm", compact_ctx["run_k_norm"]))
                self.stages.append(("q_probe_prep_w3_full_dual", compact_ctx["run_prep_w3_full_dual"]))
                chunks = compact_ctx["final_chunks"]
                for ci, ch in enumerate(chunks):
                    sfx = chr(ord("a") + ci) if len(chunks) > 1 else ""
                    g_fn = compact_ctx["k2_gather_fn"] if ci == 0 else compact_ctx["k2_gather_resume_fn"]
                    self.stages.append((f"W{wi}{sfx}_K2_zero", compact_ctx["run_zero_surv"]))
                    if wide is not None:
                        self.stages.append((
                            f"W{wi}{sfx}_K2_probe_wide_l1",
                            KernelLaunch(
                                wide["probe_l1_fn"],
                                testing.JitArguments(
                                    *wide["probe_base"],
                                    self.starts, self.ends, self._thresh_storage, ch,
                                    compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                    wide["l1"], m, n,
                                ),
                                compact_ctx["surv_cnt"],
                            ),
                        ))
                        self.stages.append((
                            f"W{wi}{sfx}_K2_probe_wide_l2",
                            KernelLaunch(
                                wide["probe_l2_fn"],
                                testing.JitArguments(
                                    *wide["probe_base"],
                                    self.starts, self.ends, self._thresh_storage, ch,
                                    compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                    wide["l2"], m, n,
                                ),
                                compact_ctx["surv_cnt"],
                            ),
                        ))
                    self.stages.append((
                        f"W{wi}{sfx}_K2_probe_l1",
                        KernelLaunch(
                            compact_ctx["k2_probe_l1_fn"],
                            testing.JitArguments(
                                *compact_ctx["probe_base"],
                                self.starts, self.ends, self._thresh_storage, ch,
                                compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                compact_ctx["d_gate_w3_l1"], m, n,
                            ),
                            compact_ctx["surv_cnt"],
                        ),
                    ))
                    self.stages.append((
                        f"W{wi}{sfx}_K2_probe_l2",
                        KernelLaunch(
                            compact_ctx["k2_probe_l2_fn"],
                            testing.JitArguments(
                                *compact_ctx["probe_base"],
                                self.starts, self.ends, self._thresh_storage, ch,
                                compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                compact_ctx["d_gate_w3_l2"], m, n,
                            ),
                            compact_ctx["surv_cnt"],
                        ),
                    ))
                    self.stages.append((
                        f"W{wi}{sfx}_K2_gather",
                        KernelLaunch(
                            g_fn,
                            testing.JitArguments(
                                *compact_ctx["gather_base"],
                                self.starts, self.ends, self._thresh_storage, cc, self.buf,
                                ch, compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                compact_ctx["next_qb"], compact_ctx["d_gate_mode"], m, n,
                            ),
                            self.buf,
                        ),
                    ))
                self.stages.append((
                    f"W{wi}_K2_dense_fb",
                    KernelLaunch(
                        compact_ctx["k2_dense_fb_fn"],
                        testing.JitArguments(
                            *gemm_base, self.dummy_dense, self.starts, self.ends,
                            self._thresh_storage, cc, self.buf, wt, m, n,
                        ),
                        self.buf,
                    ),
                ))
            elif is_last and len(self.final_wave_chunks) > 1:
                for ci, ch in enumerate(self.final_wave_chunks):
                    sfx = chr(ord("a") + ci)
                    k2_ch_fn = (
                        (k2_final_fn if use_st_k2 else k2_filt_fn)
                        if ci == 0
                        else k2_final_resume_fn
                    )
                    self.stages.append((
                        f"W{wi}{sfx}_K2",
                        KernelLaunch(
                            k2_ch_fn,
                            testing.JitArguments(
                                *gemm_base, self.dummy_dense, self.starts, self.ends,
                                self._thresh_storage, cc, self.buf, ch, m, n,
                            ),
                            self.buf,
                        ),
                    ))
            else:
                k2_wave_fn = (
                    k2_final_fn
                    if use_st_k2
                    else (
                        k2_w2_fn
                        if (wi == len(self.waves) - 2 and self.w2_tile_mult > 1)
                        else k2_filt_fn
                    )
                )
                self.stages.append((
                    f"W{wi}_K2",
                    KernelLaunch(
                        k2_wave_fn,
                        testing.JitArguments(
                            *gemm_base, self.dummy_dense, self.starts, self.ends,
                            self._thresh_storage, cc, self.buf, wt, m, n,
                        ),
                        self.buf,
                    ),
                ))
            if wi < len(self.waves) - 1:
                is_jw = wi in self.jump_cfgs
                prev_jw = (wi - 1) in self.jump_cfgs
                j_rcfg, j_ccfg = self.jump_cfgs.get(wi, (0, 0))
                k3_fn = (
                    (k3_jump_prev_fn if prev_jw else k3_jump_fn)
                    if is_jw
                    else (k3_merge_prev_fn if prev_jw else k3_merge_fn)
                )
                self.stages.append((
                    f"W{wi}_K3",
                    KernelLaunch(
                        k3_fn,
                        testing.JitArguments(
                            self.buf,
                            cc,
                            self.starts,
                            self.ends,
                            self.buf,
                            self.thresholds,
                            self.samples,
                            self.dummy_queue,
                            nc,
                            cutlass.Int32(j_rcfg),
                            cutlass.Int32(j_ccfg),
                            cutlass.Int32(
                                sum(c for _, c in self.wave_ranges[: wi + 1])
                            ),
                        ),
                        self.buf,
                    ),
                ))
                cc, nc = nc, cc
            else:
                self.stages.append((
                    f"W{wi}_K3",
                    KernelLaunch(k3_final_fn, testing.JitArguments(self.buf, cc, self.starts, self.ends, self.output, self.thresholds, self.samples, self.recovery_queue), self.output),
                ))
        self.stages.append(("K4", KernelLaunch(k4_fn, testing.JitArguments(*k4_tensors, m, n), self.output)))

    def _build_fp8_stages(
        self, q, k, weights, k_scale,
        max_smem_tiles, cols0, cols_filt, sms, use_relu_trick,
    ):
        m, n, heads, top_k, qtile = self.m, self.n, self.heads, self.top_k, self.qtile
        num_banks = self.num_banks
        splits = self.fp8_splits
        kb = k.contiguous().view(torch.uint8)
        ks_f = k_scale.contiguous().reshape(-1)
        if ks_f.dtype != torch.float32:
            raise ValueError("FP8 RatchetTopK requires float32 k_scale")
        qb_2d = q.contiguous().view(torch.uint8).reshape(-1, 128)
        raw_w_flat = weights.contiguous().reshape(-1)
        dummy_sf = self.counts_0

        gemm_base = (kb, ks_f, qb_2d, self.prepared_w_flat if use_relu_trick else raw_w_flat)
        k4_gemm_base = (kb, ks_f, qb_2d, raw_w_flat)

        def _sig(args, dynamic=()):
            res = []
            for i, t in enumerate(args):
                sh = (-1, -1) if i in dynamic else (-1, *t.shape[1:])
                res.append((t.dtype, sh))
            return tuple(res)

        setup_fn = compile_ratchet_setup(heads, use_relu_trick, False, self.weights_flat.dtype, pdl=self.pdl)
        setup_args = (
            self.weights_flat, self.prepared_w_flat, dummy_sf, dummy_sf,
            self.thresholds, self.counts_0, self.recovery_queue, self.dummy_queue,
        )

        init_c = top_k // num_banks
        pair_queries = (heads == 32 and top_k == 2048 and m % 8 == 0 and n > 4 * top_k)
        interleave_q = (
            self.use_h32_k2048_interleave
            and heads == 32
            and top_k >= 1024
            and m % 8 == 0
            and use_relu_trick
        )
        flash_epi = (heads == 32 and top_k == 512 and m >= 8192 and n >= 64 * top_k)
        use_offsets32_w0 = heads == 32 and m * cols0 < 2**31
        use_offsets32_filt = heads == 32 and m * cols_filt < 2**31
        w0_logits = self.w0_dense if self.use_w0_dense else self.dummy_dense
        k2_w0_args = (*gemm_base, w0_logits, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf_0, self.waves[0], m, n)
        k2_w0_fn = _compile_fp8_ratchet_k2(
            heads, top_k, 0, False, max_smem_tiles, cols0, sms, _sig(k2_w0_args[:-2]),
            use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
            flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_w0,
            tile_mult=1,
            w0_dense=self.use_w0_dense,
            interleave_queries=interleave_q,
            h32_int_relu=self.use_h32_int_relu,
            h32_static_loop=self.h32_static_loop,
            h32_sms_mult=self.h32_sms_mult,
            h64_int_relu=self.use_h64_int_relu,
            kv_stages=self.fp8_kv_stages,
            h64_int_mask=self.h64_int_mask,
            h32_int_mask=self.h32_int_mask,
            h32_qstages2=self.h32_qstages2,
            h32_direct_sync=self.h32_direct_sync,
            h32_static_unroll=self.h32_static_unroll,
            h32_direct_bounds=self.h32_direct_bounds,
            h64_epi1=self.h64_epi1,
        )
        k2_filt_fn = _compile_fp8_ratchet_k2(
            heads, top_k, init_c, True, max_smem_tiles, cols_filt, sms,
            _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[0])),
            use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
            flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
            tile_mult=1,
            resume_cursor=True,
            streaming_store=self.use_streaming_store,
            sorted_tiles=self.use_causal_exit,
            interleave_queries=interleave_q,
            h32_int_relu=self.use_h32_int_relu,
            h32_static_loop=self.h32_static_loop,
            h32_sms_mult=self.h32_sms_mult,
            h64_int_relu=self.use_h64_int_relu,
            kv_stages=self.fp8_kv_stages,
            h64_int_mask=self.h64_int_mask,
            h32_int_mask=self.h32_int_mask,
            h32_qstages2=self.h32_qstages2,
            h32_direct_sync=self.h32_direct_sync,
            h32_static_unroll=self.h32_static_unroll,
            h32_direct_bounds=self.h32_direct_bounds,
            h64_epi1=self.h64_epi1,
        )
        k2_w2_fn = (
            _compile_fp8_ratchet_k2(
                heads, top_k, init_c, True, self.w2_max_smem_tiles, cols_filt, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-2])),
                use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
                flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
                tile_mult=self.w2_tile_mult,
                resume_cursor=True,
                streaming_store=self.use_streaming_store,
                sorted_tiles=self.use_causal_exit,
                interleave_queries=interleave_q,
                h32_int_relu=self.use_h32_int_relu,
                h32_static_loop=self.h32_static_loop,
                h32_sms_mult=self.h32_sms_mult,
                h64_int_relu=self.use_h64_int_relu,
                kv_stages=self.fp8_kv_stages,
                h64_int_mask=self.h64_int_mask,
                h32_int_mask=self.h32_int_mask,
                h32_qstages2=self.h32_qstages2,
                h32_direct_sync=self.h32_direct_sync,
                h32_static_unroll=self.h32_static_unroll,
                h32_direct_bounds=self.h32_direct_bounds,
                h64_epi1=self.h64_epi1,
            )
            if self.w2_tile_mult > 1
            else k2_filt_fn
        )
        k2_final_fn = (
            _compile_fp8_ratchet_k2(
                heads, top_k, init_c, True, self.final_max_smem_tiles, cols_filt, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])),
                use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
                flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
                tile_mult=self.final_tile_mult,
                resume_cursor=True,
                streaming_store=self.use_streaming_store,
                sorted_tiles=self.use_causal_exit,
                interleave_queries=interleave_q,
                h32_int_relu=self.use_h32_int_relu,
                h32_static_loop=self.h32_static_loop,
                h32_sms_mult=self.h32_sms_mult,
                h64_int_relu=self.use_h64_int_relu,
                kv_stages=self.fp8_kv_stages,
                h64_int_mask=self.h64_int_mask,
                h32_int_mask=self.h32_int_mask,
                h32_qstages2=self.h32_qstages2,
                h32_direct_sync=self.h32_direct_sync,
                h32_static_unroll=self.h32_static_unroll,
                h32_direct_bounds=self.h32_direct_bounds,
                h64_epi1=self.h64_epi1,
            )
            if self.final_tile_mult > 1
            else k2_filt_fn
        )
        k2_final_resume_fn = (
            _compile_fp8_ratchet_k2(
                heads, top_k, init_c, True,
                self.final_max_smem_tiles if self.final_tile_mult > 1 else max_smem_tiles,
                cols_filt, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])),
                use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
                flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
                tile_mult=self.final_tile_mult,
                resume_cursor=True,
                streaming_store=self.use_streaming_store,
                sorted_tiles=self.use_causal_exit,
                interleave_queries=interleave_q,
                h32_int_relu=self.use_h32_int_relu,
                h32_static_loop=self.h32_static_loop,
                h32_sms_mult=self.h32_sms_mult,
                h64_int_relu=self.use_h64_int_relu,
                kv_stages=self.fp8_kv_stages,
                h64_int_mask=self.h64_int_mask,
                h32_int_mask=self.h32_int_mask,
                h32_qstages2=self.h32_qstages2,
                h32_direct_sync=self.h32_direct_sync,
                h32_static_unroll=self.h32_static_unroll,
                h32_direct_bounds=self.h32_direct_bounds,
                h64_epi1=self.h64_epi1,
            )
            if len(self.final_wave_chunks) > 1
            else None
        )

        seed_fast = True
        seed_cache12 = True
        seed_cache8 = (top_k == 1024) and self.use_k1024_cache8
        seed_mb = 0
        w0_jump = 0 in self.jump_cfgs
        w0_j_rcfg, w0_j_ccfg = self.jump_cfgs.get(0, (0, 0))
        if self.use_w0_dense:
            w0k3_fast = True
            w0k3_mb = 0
            k3_w0_fn = compile_ratchet_dense_w0_selector(
                top_k,
                num_banks,
                qtile,
                pdl=self.pdl,
                deterministic=self.deterministic,
                fast_w0k3=w0k3_fast,
                min_blocks_override=w0k3_mb,
                enable_jump=w0_jump,
                jump_cert_mode=self.w0_jump_cert,
                max_keys=self.max_dense_w0_keys,
                k3_zoom=self.use_k3_zoom and (self.max_dense_w0_keys > 8192),
            )
            k3_w0_fb_fn = compile_ratchet_dense_w0_fallback(
                top_k,
                num_banks,
                qtile,
                pdl=self.pdl,
                deterministic=self.deterministic,
                max_keys=self.max_dense_w0_keys,
            )
            k3_w0_fb_args = (self.w0_dense, self.waves[0], self.starts, self.ends, self.buf, self.thresholds, self.samples, self.dummy_queue, self.counts_a)
            k3_w0_args = (*k3_w0_fb_args, cutlass.Int32(w0_j_rcfg), cutlass.Int32(w0_j_ccfg))
        else:
            k3_w0_fn = compile_ratchet_seed_selector(
                top_k,
                num_banks,
                qtile,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=False,
                enable_jump=w0_jump,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                cache8=seed_cache8,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            k3_w0_fb_fn = None
            k3_w0_fb_args = None
            k3_w0_args = (
                self.buf_0,
                self.counts_0,
                self.starts,
                self.ends,
                self.buf,
                self.thresholds,
                self.samples,
                self.dummy_queue,
                self.counts_a,
                cutlass.Int32(w0_j_rcfg),
                cutlass.Int32(w0_j_ccfg),
                cutlass.Int32(self.wave_ranges[0][1]),
            )
        k3_merge_fn = compile_ratchet_seed_selector(
            top_k,
            num_banks,
            qtile,
            pdl=self.pdl,
            deterministic=self.deterministic,
            has_prior_bounds=True,
            enable_jump=False,
            prev_wave_jumped=False,
            seed_fast=seed_fast,
            cache12=seed_cache12,
            cache8=seed_cache8,
            min_blocks_override=seed_mb,
            tail_unroll4=self.use_seed_tail4,
            jump_cert_mode=self.seed_jump_cert,
            k3_zoom=self.use_k3_zoom,
        )
        need_merge_prev = any(
            (wi not in self.jump_cfgs) and ((wi - 1) in self.jump_cfgs)
            for wi in range(1, len(self.waves) - 1)
        )
        k3_merge_prev_fn = (
            compile_ratchet_seed_selector(
                top_k,
                num_banks,
                qtile,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=False,
                prev_wave_jumped=True,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                cache8=seed_cache8,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            if need_merge_prev
            else k3_merge_fn
        )
        k3_jump_fn = (
            compile_ratchet_seed_selector(
                top_k,
                num_banks,
                qtile,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=True,
                prev_wave_jumped=False,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                cache8=seed_cache8,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            if (self.use_jump and self.jump_wave_idx > 0)
            else k3_merge_fn
        )
        k3_jump_prev_fn = (
            compile_ratchet_seed_selector(
                top_k,
                num_banks,
                qtile,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=True,
                prev_wave_jumped=True,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                cache8=seed_cache8,
                min_blocks_override=seed_mb,
                tail_unroll4=self.use_seed_tail4,
                jump_cert_mode=self.seed_jump_cert,
                k3_zoom=self.use_k3_zoom,
            )
            if len(self.jump_cfgs) > 1
            else k3_jump_fn
        )

        final_counts = self.counts_a if ((len(self.waves) - 1) % 2 == 1) else self.counts_b
        sel_args = (self.buf, final_counts, self.starts, self.ends, self.output, self.thresholds, self.samples, self.recovery_queue)
        if self.deterministic:
            from .deterministic import CandidateSelector
            from .sparse.compile import compile_call

            k3_final_fn = compile_call(
                CandidateSelector,
                sel_args,
                top_k,
                ((n + 8191) // 8192) * 8192,
                qtile,
                num_banks,
                cutlass.Float32,
                False,
                self.pdl,
                False,
                sort=self.sort,
            )
        else:
            sel_sig = tuple((t.dtype, t.ndim) for t in sel_args)
            if num_banks == 8:
                k3_final_fn = compile_mxfp4_final_selector(
                    top_k,
                    cutlass.Float32,
                    15,
                    sel_sig,
                    qblock=qtile,
                    precounted=True,
                    wide_cache=True,
                    candidate_cols=cols_filt,
                    offsets32=(self.buf.numel() < 2**31),
                    compact=(heads == 32),
                    pdl=self.pdl,
                )
            else:
                k3_final_fn = compile_fp8_final_selector(
                    top_k,
                    cutlass.Float32,
                    15,
                    sel_sig,
                    qblock=qtile,
                    precounted=True,
                    wide_cache=True,
                    compact=(heads == 32),
                    pdl=self.pdl,
                    candidate_cols=cols_filt,
                )
        k4_tensors = (*k4_gemm_base, self.k4_dense, self.starts, self.ends, self._thresh_storage, final_counts, self.k4_candidates, self.output, self.recovery_counters, self.recovery_queue, self.samples)
        tuning = dict(max_w_in_reg=16, num_epi_subtiles=4, math_registers=208, store_registers=88, max_umma_pipeline=True)
        if heads == 32:
            tuning.update(max_w_in_reg=32, num_epi_subtiles=1)
        recovery_splits = 16
        k4_fn = compile_recovery_k4(
            "fp8", "recover", top_k, cols_filt, False, cutlass.Float32,
            min(sms // recovery_splits, self.recovery_rows // qtile) * recovery_splits,
            recovery_splits, 512,
            _sig(k4_tensors, dynamic=(4, 9)), use_relu_trick, tuple(sorted(tuning.items())),
            heads=heads, glm_mid_idle=False, glm_short_recovery=False, pdl=self.pdl,
            native_bf16=False, native_fp16=False, deterministic=self.deterministic, sort=self.sort,
        )

        compact_ctx = None
        if self.use_smem_compact:
            def compact_stage(fn, *args, **kwargs):
                # Expose pool tensors to the wrapper's regular KernelLaunch rebinder.
                return KernelLaunch(fn, testing.JitArguments(*args, **kwargs), self.buf)

            from .fp8_compact_gather_filter import compile_fp8_compact_gather_k2
            from .fp8_probe_filter import compile_fp8_probe_filter
            from .fp8_smem_compact_filter import compile_fp8_smem_compact_k2
            from .ratchet_probe_prep import (
                build_gate_sample_row_ids,
                prepare_retained_prefix_samples,
                check_npos_shortcircuit,
                compute_k_norm,
                compute_k_scale_norm,
                eval_w2_online_gate,
                eval_w2_online_gate_dual_l,
                prepare_q_probe,
            )

            compact_arch = (
                os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_ARCH", "twopass")
                .strip()
                .lower()
            )
            q_fp8 = q.contiguous().view(torch.float8_e4m3fn)
            k_fp8 = k.contiguous().view(torch.float8_e4m3fn)
            w_2d = weights.contiguous().reshape(m, heads)
            wf_compact = (
                self.prepared_w_flat
                if use_relu_trick
                else (raw_w_flat if raw_w_flat.dtype == torch.float32 else raw_w_flat.float())
            )
            default_slots = 16 if heads == 32 else 20
            probe_slots = int(os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS") or default_slots)
            if compact_arch == "singlepass":
                probe_slots = 16
            supported_slots = (8, 12, 16) if heads == 32 else (16, 20, 24, 28, 32)
            if probe_slots not in supported_slots:
                raise ValueError(f"Unsupported FLASHINFER_RATCHET_SMEM_COMPACT_SLOTS={probe_slots}")
            neg_dirs_raw = (
                os.environ.get("FLASHINFER_RATCHET_NUM_NEG_DIRS", "dual")
                .strip()
                .lower()
            )
            if compact_arch == "singlepass":
                dual_l_mode = False
                num_neg_dirs = 2
            elif neg_dirs_raw in ("dual", "auto"):
                dual_l_mode = True
                num_neg_dirs = 2
            else:
                dual_l_mode = False
                num_neg_dirs = int(neg_dirs_raw)
                if num_neg_dirs not in (0, 1, 2):
                    raise ValueError(
                        f"Unsupported FLASHINFER_RATCHET_NUM_NEG_DIRS={neg_dirs_raw}"
                    )
            phase4a_env = os.environ.get("FLASHINFER_RATCHET_PHASE4A", "1").strip().lower()
            use_phase4a = (
                phase4a_env in ("1", "true", "on", "yes")
                and compact_arch == "twopass"
                and dual_l_mode
            )
            phase4a_metric = (
                os.environ.get("FLASHINFER_RATCHET_PHASE4A_METRIC", "geom_mean_res")
                .strip()
                .lower()
            )
            h64_wide_slots = (
                int(os.environ.get("FLASHINFER_RATCHET_H64_WIDE_SLOTS", "0"))
                if (use_phase4a and heads == 64 and probe_slots == 20)
                else 0
            )
            if h64_wide_slots not in (0, 24, 28, 32):
                raise ValueError(f"Unsupported FLASHINFER_RATCHET_H64_WIDE_SLOTS={h64_wide_slots}")
            compact_w2 = (
                compact_arch == "twopass"
                and len(self.waves) >= 4
                and os.environ.get(
                    "FLASHINFER_RATCHET_COMPACT_W2",
                    "1" if heads == 64 and self.wave_ranges[-2][1] >= 512 else "0",
                ) != "0"
            )

            k_norm_buf = torch.empty((n,), device=self.dev, dtype=torch.float32)
            k_sn_buf = torch.empty((n, 2), device=self.dev, dtype=torch.float32)
            alloc_slots = max(probe_slots, h64_wide_slots)
            q_probe_alloc = torch.empty((m, alloc_slots, 128), device=self.dev, dtype=torch.float8_e4m3fn)
            w_probe_alloc = torch.empty((m, alloc_slots), device=self.dev, dtype=torch.float32)
            q_probe_buf = q_probe_alloc.view(-1)[: m * probe_slots * 128].view(m, probe_slots, 128)
            w_probe_buf = w_probe_alloc.view(-1)[: m * probe_slots].view(m, probe_slots)
            guard_buf = torch.empty((m, 2), device=self.dev, dtype=torch.float32)
            scratch_buf = torch.empty(
                (m, 8 if (not dual_l_mode and num_neg_dirs == 0) else 4),
                device=self.dev,
                dtype=torch.float32,
            )
            coeff_buf = torch.empty(
                (m, 2 if (dual_l_mode or num_neg_dirs == 0) else num_neg_dirs, heads),
                device=self.dev,
                dtype=torch.float32,
            )
            d_gate_mode = torch.ones((1,), device=self.dev, dtype=torch.int32)
            d_gate_w2 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
            d_gate_w2_l1 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
            d_gate_w2_l2 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
            d_gate_w3_l1 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
            d_gate_w3_l2 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
            d_gate_stats = torch.zeros((4,), device=self.dev, dtype=torch.int32)
            d_gate_w2_stats = torch.zeros((4,), device=self.dev, dtype=torch.int32)
            tmp_stats_l1 = torch.zeros((4,), device=self.dev, dtype=torch.int32)
            tmp_stats_l2 = torch.zeros((4,), device=self.dev, dtype=torch.int32)
            d_gate_f32 = self._thresh_storage[self._dense_gate_offset : self._dense_gate_offset + 1]
            d_gate_w2_f32 = self._thresh_storage[self._dense_gate_w2_offset : self._dense_gate_w2_offset + 1]

            # Deterministic 32 stratified key positions drawn exclusively from prefix waves
            # (W0..W_{last-2} when compact_w2 is enabled so zero leakage from W2 or W3!)
            pre_wave_end = len(self.waves) - (2 if compact_w2 else 1)
            pre_tiles_256 = []
            for p_wi in range(max(1, pre_wave_end)):
                raw_t = self.waves[p_wi].reshape(-1).cpu().tolist()
                if p_wi >= self.supertile_from_wave:
                    for st_id in raw_t:
                        pre_tiles_256.extend(st_id * 8 + off for off in range(8))
                else:
                    pre_tiles_256.extend(raw_t)
            if not pre_tiles_256:
                pre_tiles_256 = [0]
            samp_ids_list = [
                min(n - 1, pre_tiles_256[(j * len(pre_tiles_256)) // 32] * 256 + 127)
                for j in range(32)
            ]
            samp_ids_buf = torch.tensor(samp_ids_list, device=self.dev, dtype=torch.int32)

            fit_samples = samp_ids_buf
            retained_stage = None
            if heads == 32 and probe_slots == 16 and dual_l_mode and not compact_w2:
                prefix = bytearray(self.nt)
                for tile in pre_tiles_256:
                    prefix[tile] = 1
                prefix_mask = torch.tensor(list(prefix), dtype=torch.uint8, device=self.dev)
                fit_samples = torch.empty((m, 32), dtype=torch.int32, device=self.dev)
                retained_stage = compact_stage(
                    prepare_retained_prefix_samples, self.buf, self.starts, self.ends,
                    prefix_mask, samp_ids_buf, d_gate_mode, fit_samples,
                    num_keys=n, top_k=top_k, banks=self.num_banks, bank_span=self.bank_span,
                )

            w2_wi = len(self.waves) - 2
            if w2_wi >= self.supertile_from_wave:
                w2_raw = self.waves[w2_wi].reshape(-1).cpu().tolist()
                w2_tiles_256 = torch.tensor(
                    [st_id * 8 + off for st_id in w2_raw for off in range(8)],
                    device=self.dev,
                    dtype=torch.int32,
                )
            else:
                w2_tiles_256 = self.waves[w2_wi].reshape(-1).contiguous()

            w1_tiles_256 = (
                self.waves[len(self.waves) - 3].reshape(-1).contiguous()
                if compact_w2
                else w2_tiles_256
            )

            force_mode = int(os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_FORCE", "0") or "0")
            if force_mode > 0:
                npos_max_frac = 1.01
                bypass_thresh = 100.0
            elif force_mode < 0:
                npos_max_frac = -1.0
                bypass_thresh = -1.0
            else:
                npos_max_frac = (0.78 if heads == 32 else 0.65) if use_phase4a else 0.65
                bypass_thresh = float(
                    os.environ.get("FLASHINFER_RATCHET_SMEM_COMPACT_BYPASS_THRESH", "0.96")
                )

            tile_mult_final = self.final_tile_mult if (len(self.waves) - 1 >= self.supertile_from_wave) else 1
            smem_tiles_final = self.final_max_smem_tiles if tile_mult_final > 1 else max_smem_tiles
            # For H=32 K=2048, Dense fallback retains fast super-tile W_{last} (tile_mult=4 -> 1.00x bypass),
            # while Probe+Gather expand those exact tiles to tile_mult=1 (256-key granularity)!
            compact_tm_final = 1 if (heads == 32 and tile_mult_final > 1) else tile_mult_final
            if heads == 32 and tile_mult_final > 1:
                _st_offs = torch.arange(tile_mult_final, device=self.dev, dtype=torch.int32)
                _h32_tiles_256 = (self.waves[-1].unsqueeze(-1) * tile_mult_final + _st_offs).reshape(1, -1)
                if self.compact_w3_chunks >= 2:
                    physical_tiles = _h32_tiles_256.sort(dim=1).values
                    final_chunks = [
                        part.clone(memory_format=torch.contiguous_format)
                        for part in physical_tiles.tensor_split(min(self.compact_w3_chunks, physical_tiles.shape[1]), dim=1)
                        if part.shape[1]
                    ]
                else:
                    final_chunks = [_h32_tiles_256.contiguous()]
            else:
                final_chunks = self.final_wave_chunks if len(self.final_wave_chunks) > 1 else [self.waves[-1]]
                if heads == 32 and self.compact_w3_chunks >= 2:
                    # Partition only the compact arm. Dense fallback retains its original tile order and launch.
                    physical_tiles = self.waves[-1].sort(dim=1).values
                    final_chunks = [part.clone(memory_format=torch.contiguous_format) for part in physical_tiles.tensor_split(min(self.compact_w3_chunks, physical_tiles.shape[1]), dim=1)
                                    if part.shape[1]]
            compact_smem_tiles = smem_tiles_final
            if heads == 32:
                longest_chunk = max(ch.shape[1] for ch in final_chunks)
                compact_smem_tiles = ((longest_chunk + 31) // 32) * 32

            dense_fb_chunks = self.final_wave_chunks
            k2_dense_fb_fn = _compile_fp8_ratchet_k2(
                heads, top_k, init_c, True, smem_tiles_final, cols_filt, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, dense_fb_chunks[0])),
                use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
                flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
                tile_mult=tile_mult_final,
                resume_cursor=True,
                dense_gate_offset=self._dense_gate_offset,
                streaming_store=self.use_streaming_store,
                sorted_tiles=self.use_causal_exit,
                interleave_queries=interleave_q,
                h32_int_relu=self.use_h32_int_relu,
                h32_static_loop=self.h32_static_loop,
                h32_sms_mult=self.h32_sms_mult,
                h64_int_relu=self.use_h64_int_relu,
                kv_stages=self.fp8_kv_stages,
                h64_int_mask=self.h64_int_mask,
                h32_int_mask=self.h32_int_mask,
                h32_qstages2=self.h32_qstages2,
                h32_direct_sync=self.h32_direct_sync,
                h32_static_unroll=self.h32_static_unroll,
                h32_direct_bounds=self.h32_direct_bounds,
                h64_epi1=self.h64_epi1,
            )
            k2_dense_fb_resume_fn = (
                k2_dense_fb_fn
                if (len(dense_fb_chunks) > 1 or (heads != 32 and len(final_chunks) > 1))
                else None
            )

            qp_u8_2d = q_probe_buf.view(torch.uint8).reshape(-1, 128)
            wp_1d = w_probe_buf.reshape(-1)
            self._compact_d_gate_mode = d_gate_mode
            self._compact_d_gate_stats = d_gate_stats

            if compact_arch == "singlepass":
                k2_compact_fn = compile_fp8_smem_compact_k2(
                    probe_slots=probe_slots,
                    init_cursor=init_c,
                    strict_gt=True,
                    max_smem_tiles=smem_tiles_final,
                    cand_cols=cols_filt,
                    sms=sms,
                    use_relu_trick=use_relu_trick,
                    weights_prepared=use_relu_trick,
                    pdl=self.pdl,
                    tile_mult=compact_tm_final,
                    resume_cursor=True,
                )
                k2_compact_resume_fn = k2_compact_fn if len(final_chunks) > 1 else None
                self._compact_owners = (
                    q_fp8, k_fp8, w_2d, wf_compact, k_norm_buf, q_probe_buf, w_probe_buf,
                    guard_buf, scratch_buf, coeff_buf, d_gate_mode, d_gate_stats,
                    samp_ids_buf, w2_tiles_256, qp_u8_2d, wp_1d,
                )
                compact_ctx = dict(
                    arch="singlepass",
                    run_k_norm=compact_stage(compute_k_norm, k_fp8, out=k_norm_buf),
                    run_npos=compact_stage(check_npos_shortcircuit,
                        w_2d, d_gate_mode, d_gate_stats, max_pos_frac=npos_max_frac, heads=heads, num_slots=probe_slots
                    ),
                    run_prep=compact_stage(prepare_q_probe,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, d_gate_mode,
                        num_slots=probe_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                    ),
                    run_w2_gate=compact_stage(eval_w2_online_gate,
                        q_probe_buf, w_probe_buf, guard_buf, self.thresholds, self.starts, self.ends,
                        k_fp8, ks_f, k_norm_buf, w2_tiles_256, d_gate_mode, d_gate_stats,
                        heads=heads, num_slots=probe_slots, num_neg_dirs=num_neg_dirs, group_size=4,
                        use_relu_trick=use_relu_trick, bypass_thresh=bypass_thresh,
                        gate_f32_out=d_gate_f32,
                    ),
                    compact_base=(kb, ks_f, k_norm_buf, qb_2d, wf_compact, qp_u8_2d, wp_1d, guard_buf),
                    d_gate_mode=d_gate_mode,
                    k2_compact_fn=k2_compact_fn,
                    k2_compact_resume_fn=k2_compact_resume_fn,
                    k2_dense_fb_fn=k2_dense_fb_fn,
                    k2_dense_fb_resume_fn=k2_dense_fb_resume_fn,
                )
            else:
                block_q_macro = (256 // (probe_slots * 4)) * 4
                sg_per_macro = block_q_macro // 4
                num_macro_pad = (m + block_q_macro - 1) // block_q_macro
                num_sg_pad = max((m + 3) // 4, num_macro_pad * sg_per_macro)
                small_slots = (
                    int(os.environ.get("FLASHINFER_RATCHET_H32_SMALL_SLOTS", "8"))
                    if heads == 32 else 0
                )
                choose_width = (
                    probe_slots == 16 and dual_l_mode and force_mode == 0
                    and small_slots in (8, 12)
                )
                if choose_width:
                    small_macro = (256 // (4*small_slots))*4
                    num_sg_pad = max(num_sg_pad, ((m + small_macro-1)//small_macro)*(small_macro//4))
                if probe_slots in (20, 24, 28, 32) and num_macro_pad >= 16:
                    probe_splits = 3
                elif num_macro_pad >= 4:
                    probe_splits = 2
                else:
                    probe_splits = 1
                splits_ov = int(os.environ.get("FLASHINFER_RATCHET_PROBE_SPLITS", "0") or "0")
                if splits_ov in (1, 2, 3):
                    probe_splits = splits_ov
                gather_mode = (
                    os.environ.get("FLASHINFER_RATCHET_GATHER_MODE", "cp_async")
                    .strip()
                    .lower()
                )
                num_surv_banks = 4 * probe_splits
                w2_tm = (
                    (self.final_tile_mult if (w2_wi >= self.supertile_from_wave) else 1)
                    if compact_w2
                    else 1
                )
                max_chunk_keys = max(
                    max(ch.shape[1] for ch in final_chunks) * 256 * compact_tm_final,
                    (self.waves[w2_wi].shape[1] * 256 * w2_tm) if compact_w2 else 0,
                )
                bank_align = num_surv_banks * 128
                cap_max = 229376 if probe_slots == 16 else 196608
                cap_frac = 75 if probe_slots == 16 else 65
                surv_cap = max(
                    bank_align,
                    min(
                        ((max_chunk_keys * cap_frac // 100 + bank_align - 1) // bank_align) * bank_align,
                        (cap_max // bank_align) * bank_align,
                    ),
                )
                if heads == 32:
                    # One warp owns at most 32 keys from each 128-key tile in its split.
                    def bank_bound(entries, tile_mult):
                        return ((entries + probe_splits - 1) // probe_splits) * (64 * tile_mult)
                    max_bank = bank_bound(max(ch.shape[1] for ch in final_chunks), compact_tm_final)
                    if compact_w2:
                        max_bank = max(max_bank, bank_bound(self.waves[w2_wi].shape[1], w2_tm))
                    surv_cap = num_surv_banks * ((max_bank + 127) // 128 * 128)
                surv_ids_buf = torch.empty((num_sg_pad, surv_cap), device=self.dev, dtype=torch.int32)
                # The bank counts and work-stealing cursor reset together before each Gather.
                gather_counters = torch.zeros((num_sg_pad + 1, 12), device=self.dev, dtype=torch.int32)
                surv_cnt_buf = gather_counters[:-1]
                next_qb_buf = gather_counters[-1, :1]

                # Empirically calibrated SM100 two-pass cost model (v15 B200 fit):
                # cost = s1_cost + fixed_ovh_frac + s2_mult * p_hat + margin(0.04) < bypass_thresh(0.96)
                h32_euc_fixed_frac = 0.0
                h32_p4a_fixed_frac = 0.0
                if heads == 32 and use_phase4a:
                    dense_w3_ms = max(
                        1.0, (self.wave_ranges[-1][1] / 3280.0) * 21.0 * (m / 8192.0)
                    )
                    h32_euc_fixed_frac = (0.45 + 0.45 * (m / 8192.0)) / dense_w3_ms
                    h32_p4a_fixed_frac = (1.60 + 0.80 * (m / 8192.0)) / dense_w3_ms
                    gate_s1_cost = (
                        {8: 0.40, 12: 0.48, 16: 0.56}.get(probe_slots, 0.56)
                        + h32_euc_fixed_frac
                    )
                    gate_s2_mult = 6.5
                else:
                    gate_s1_cost = {16: 0.32, 20: 0.41, 24: 0.48, 28: 0.52, 32: 0.56}.get(probe_slots, 0.41)
                    gate_s2_mult = 4.25 if (use_phase4a and heads == 64) else 3.85
                if heads == 64 and probe_slots == 20 and not compact_w2 and self.nt <= 1024:
                    # Account for the measured fixed cost before a short final wave.
                    final_tiles = self.waves[-1].shape[1] * tile_mult_final
                    dense_w3_ms = 1.48e-6 * m * final_tiles
                    gate_s1_cost += 0.5 / dense_w3_ms
                gate_margin = 0.04

                slot_major = heads == 32 and probe_slots == 16 and dual_l_mode
                if dual_l_mode:
                    k2_probe_fn = None
                    k2_probe_l1_fn = compile_fp8_probe_filter(
                        num_heads=heads,
                        slot_major=slot_major,
                        probe_slots=probe_slots,
                        num_neg_dirs=1,
                        max_smem_tiles=compact_smem_tiles,
                        sms=sms,
                        splits=probe_splits,
                        use_relu_trick=use_relu_trick,
                        pdl=self.pdl,
                        tile_mult=compact_tm_final,
                    )
                    k2_probe_l2_fn = compile_fp8_probe_filter(
                        num_heads=heads,
                        slot_major=slot_major,
                        probe_slots=probe_slots,
                        num_neg_dirs=2,
                        max_smem_tiles=compact_smem_tiles,
                        sms=sms,
                        splits=probe_splits,
                        use_relu_trick=use_relu_trick,
                        pdl=self.pdl,
                        tile_mult=compact_tm_final,
                    )
                else:
                    k2_probe_fn = compile_fp8_probe_filter(
                        num_heads=heads,
                        probe_slots=probe_slots,
                        num_neg_dirs=num_neg_dirs,
                        max_smem_tiles=compact_smem_tiles,
                        sms=sms,
                        splits=probe_splits,
                        use_relu_trick=use_relu_trick,
                        pdl=self.pdl,
                        tile_mult=compact_tm_final,
                    )
                    k2_probe_l1_fn = None
                    k2_probe_l2_fn = None
                k2_gather_fn = compile_fp8_compact_gather_k2(
                    num_heads=heads, output_splits=splits,
                    init_cursor=init_c,
                    strict_gt=True,
                    max_smem_tiles=compact_smem_tiles,
                    cand_cols=cols_filt,
                    sms=sms,
                    num_surv_banks=num_surv_banks,
                    gather_mode=gather_mode,
                    use_relu_trick=use_relu_trick,
                    weights_prepared=use_relu_trick,
                    pdl=self.pdl,
                    tile_mult=compact_tm_final,
                    resume_cursor=True,
                )
                k2_gather_resume_fn = k2_gather_fn if len(final_chunks) > 1 else None
                k2_w2_probe_fn = None
                k2_w2_probe_l1_fn = None
                k2_w2_probe_l2_fn = None
                k2_w2_gather_fn = None
                k2_w2_dense_fb_fn = None
                if compact_w2:
                    w2_tm = self.final_tile_mult if (w2_wi >= self.supertile_from_wave) else 1
                    w2_smem_t = self.final_max_smem_tiles if w2_tm == 8 else max_smem_tiles
                    if dual_l_mode:
                        k2_w2_probe_l1_fn = compile_fp8_probe_filter(
                            num_heads=heads,
                            probe_slots=probe_slots,
                            num_neg_dirs=1,
                            max_smem_tiles=w2_smem_t,
                            sms=sms,
                            splits=probe_splits,
                            use_relu_trick=use_relu_trick,
                            pdl=self.pdl,
                            tile_mult=w2_tm,
                        )
                        k2_w2_probe_l2_fn = compile_fp8_probe_filter(
                            num_heads=heads,
                            probe_slots=probe_slots,
                            num_neg_dirs=2,
                            max_smem_tiles=w2_smem_t,
                            sms=sms,
                            splits=probe_splits,
                            use_relu_trick=use_relu_trick,
                            pdl=self.pdl,
                            tile_mult=w2_tm,
                        )
                    else:
                        k2_w2_probe_fn = compile_fp8_probe_filter(
                            num_heads=heads,
                            probe_slots=probe_slots,
                            num_neg_dirs=num_neg_dirs,
                            max_smem_tiles=w2_smem_t,
                            sms=sms,
                            splits=probe_splits,
                            use_relu_trick=use_relu_trick,
                            pdl=self.pdl,
                            tile_mult=w2_tm,
                        )
                    k2_w2_gather_fn = compile_fp8_compact_gather_k2(
                        num_heads=heads, output_splits=splits,
                        init_cursor=init_c,
                        strict_gt=True,
                        max_smem_tiles=w2_smem_t,
                        cand_cols=cols_filt,
                        sms=sms,
                        num_surv_banks=num_surv_banks,
                        gather_mode=gather_mode,
                        use_relu_trick=use_relu_trick,
                        weights_prepared=use_relu_trick,
                        pdl=self.pdl,
                        tile_mult=w2_tm,
                        resume_cursor=True,
                    )
                    k2_w2_dense_fb_fn = _compile_fp8_ratchet_k2(
                        heads, top_k, init_c, True, w2_smem_t, cols_filt, sms,
                        _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[w2_wi])),
                        use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
                        flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
                        tile_mult=w2_tm,
                        resume_cursor=True,
                        dense_gate_offset=self._dense_gate_w2_offset,
                        streaming_store=self.use_streaming_store,
                        sorted_tiles=self.use_causal_exit,
                        interleave_queries=interleave_q,
                        h32_int_relu=self.use_h32_int_relu,
                        h32_static_loop=self.h32_static_loop,
                        h32_sms_mult=self.h32_sms_mult,
                        h64_int_relu=self.use_h64_int_relu,
                        kv_stages=self.fp8_kv_stages,
                        h64_int_mask=self.h64_int_mask,
                        h32_int_mask=self.h32_int_mask,
                        h32_qstages2=self.h32_qstages2,
                        h32_direct_sync=self.h32_direct_sync,
                        h32_static_unroll=self.h32_static_unroll,
                        h32_direct_bounds=self.h32_direct_bounds,
                        h64_epi1=self.h64_epi1,
                    )
                gate_sample_groups = 8 if dual_l_mode and self.wave_ranges[-2][1] < 512 else 32
                gate_row_ids_buf = build_gate_sample_row_ids(
                    m, group_size=4, num_sample_groups=gate_sample_groups, device=self.dev
                )
                sampled_planes = None
                gate_sample_tiles = 16 if (use_phase4a and heads == 64) else 8
                gate_partials = None
                if dual_l_mode:
                    gate_partials = torch.empty((2, gate_sample_groups, 2 * gate_sample_tiles, 2), device=self.dev, dtype=torch.int32)
                    rows = gate_row_ids_buf.numel()
                    sampled_planes = tuple(
                        buf.new_empty((2, rows) + buf.shape[1:])
                        for buf in (q_probe_buf, w_probe_buf, guard_buf, scratch_buf, coeff_buf)
                    )
                p4a_owners = ()
                run_metric_fit = None
                h32_twotier = None
                if use_phase4a:
                    from .ratchet_phase4a import (
                        commit_h32_p4a_gates,
                        compute_k_scale_norm_metric,
                        decide_h32_phase4a_upgrade,
                        eval_w2_online_gate_dual_l_phase4a,
                        fit_geom_mean_metric_device,
                        prepare_q_probe_phase4a,
                        select_h64_wide,
                    )

                    # 2048 stratified prefix keys across all prefix tiles (captures global RoPE/multi-doc key covariance!)
                    n_cal_keys = min(2048, len(pre_tiles_256) * 256)
                    cal_key_list = [
                        min(
                            n - 1,
                            pre_tiles_256[(j * len(pre_tiles_256)) // n_cal_keys] * 256
                            + ((j * 37 + 13) & 255),
                        )
                        for j in range(n_cal_keys)
                    ]
                    metric_key_ids_buf = torch.tensor(cal_key_list, device=self.dev, dtype=torch.int32)
                    n_cal_rows = min(128, m)
                    metric_row_ids_buf = torch.linspace(
                        0, max(0, m - 1), steps=n_cal_rows, device=self.dev
                    ).long().to(torch.int32)
                    c_hi_buf = torch.empty((128, 128), device=self.dev, dtype=torch.bfloat16)
                    c_lo_buf = torch.empty((128, 128), device=self.dev, dtype=torch.bfloat16)
                    cinv_hi_t_buf = torch.empty((128, 128), device=self.dev, dtype=torch.bfloat16)
                    cinv_lo_t_buf = torch.empty((128, 128), device=self.dev, dtype=torch.bfloat16)
                    cinv_f32_buf = torch.empty((128, 128), device=self.dev, dtype=torch.float32)
                    metric_meta_buf = torch.zeros((4,), device=self.dev, dtype=torch.float32)
                    eye_buf = torch.eye(128, device=self.dev, dtype=torch.float32)
                    eye3_buf = 3.0 * eye_buf
                    ns_scratch_bufs = tuple(
                        torch.empty((128, 128), device=self.dev, dtype=torch.float32) for _ in range(6)
                    )
                    p4a_owners = (
                        q_probe_alloc, w_probe_alloc,
                        metric_key_ids_buf, metric_row_ids_buf,
                        c_hi_buf, c_lo_buf, cinv_hi_t_buf, cinv_lo_t_buf,
                        cinv_f32_buf, metric_meta_buf, eye_buf, eye3_buf, *ns_scratch_bufs,
                    )
                    run_metric_fit = compact_stage(
                        fit_geom_mean_metric_device,
                        k_fp8, q_fp8, w_2d, metric_key_ids_buf, metric_row_ids_buf,
                        m_raw_ref=(12 if heads == 32 else 16),
                        mode=phase4a_metric,
                        c_hi_out=c_hi_buf, c_lo_out=c_lo_buf,
                        cinv_hi_t_out=cinv_hi_t_buf, cinv_lo_t_out=cinv_lo_t_buf,
                        cinv_f32_out=cinv_f32_buf, metric_meta_out=metric_meta_buf,
                        eye_buf=eye_buf, eye3_buf=eye3_buf, ns_scratch=ns_scratch_bufs,
                    )

                use_h32_twotier = (
                    use_phase4a
                    and heads == 32
                    and choose_width
                    and (not compact_w2)
                    and force_mode == 0
                    and os.environ.get("FLASHINFER_RATCHET_H32_TWOTIER", "1").strip().lower() not in ("0", "false", "off", "no")
                )

                small = None
                if choose_width:
                    from .ratchet_probe_prep import select_h32_width
                    small_q = q_probe_buf.view(-1)[:m*small_slots*128].view(m,small_slots,128)
                    small_w = w_probe_buf.view(-1)[:m*small_slots].view(m,small_slots)
                    large_only = torch.zeros_like(d_gate_mode)
                    gather_eight = small_slots == 8 and os.environ.get("FLASHINFER_RATCHET_H32_SMALL_GATHER_Q","8") == "8"
                    small_mode, small_l1, small_l2 = (torch.zeros_like(d_gate_mode) for _ in range(3))
                    small_stats = torch.zeros_like(d_gate_stats)
                    small_planes = tuple(buf.new_empty((2,rows)+buf.shape[1:])
                                         for buf in (small_q,small_w,guard_buf,scratch_buf,coeff_buf))
                    small_fns = tuple(compile_fp8_probe_filter(
                        num_heads=32, probe_slots=small_slots, num_neg_dirs=l, union_eight=gather_eight,
                        max_smem_tiles=compact_smem_tiles, sms=sms,splits=probe_splits,
                        use_relu_trick=use_relu_trick,pdl=self.pdl,tile_mult=compact_tm_final) for l in (1,2))
                    small_gather = {}
                    if gather_eight:
                        sg_fn = compile_fp8_compact_gather_k2(
                            num_heads=32,output_splits=splits,paired_queries=True,init_cursor=init_c,
                            strict_gt=True,max_smem_tiles=compact_smem_tiles,cand_cols=cols_filt,sms=sms,
                            num_surv_banks=num_surv_banks,gather_mode=gather_mode,use_relu_trick=use_relu_trick,
                            weights_prepared=use_relu_trick,pdl=self.pdl,tile_mult=compact_tm_final,resume_cursor=True)
                        small_gather[False] = sg_fn
                        if len(final_chunks) > 1:
                            small_gather[True] = sg_fn
                    if use_phase4a and not use_h32_twotier:
                        small_check = compact_stage(
                            eval_w2_online_gate_dual_l_phase4a,
                            q_fp8, w_2d, self.thresholds, self.starts, self.ends, k_fp8, ks_f, k_norm_buf,
                            samp_ids_buf, gate_row_ids_buf, w2_tiles_256, small_q, small_w, guard_buf, scratch_buf, coeff_buf,
                            cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                            d_gate_mode, small_l1, small_l2, small_mode, small_stats, tmp_stats_l1, tmp_stats_l2,
                            heads=heads, num_slots=small_slots, group_size=4, num_sample_groups=gate_sample_groups,
                            num_sample_tiles=gate_sample_tiles, count_partials=gate_partials, use_relu_trick=use_relu_trick,
                            margin=0.04, bypass_thresh=bypass_thresh, s1_cost_l1=0.40 if small_slots==8 else 0.48,
                            s1_cost_l2=0.40 if small_slots==8 else 0.48, s2_mult=6.5, sampled_planes=small_planes,
                        )
                        small_prep = compact_stage(
                            prepare_q_probe_phase4a,
                            q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, small_l1,
                            cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                            alternate_l2_gate=small_l2, num_slots=small_slots, num_neg_dirs=1, use_relu_trick=use_relu_trick,
                            q_probe_out=small_q, w_probe_out=small_w, guard_out=guard_buf, scratch_out=scratch_buf, coeff_out=coeff_buf,
                        )
                    else:
                        small_s1_euc = (0.40 if small_slots == 8 else 0.48) + h32_euc_fixed_frac
                        small_check = compact_stage(eval_w2_online_gate_dual_l,
                            q_fp8,w_2d,self.thresholds,self.starts,self.ends,k_fp8,ks_f,k_norm_buf,
                            samp_ids_buf,gate_row_ids_buf,w2_tiles_256,small_q,small_w,guard_buf,scratch_buf,coeff_buf,
                            d_gate_mode,small_l1,small_l2,small_mode,small_stats,tmp_stats_l1,tmp_stats_l2,
                            heads=heads,num_slots=small_slots,group_size=4,num_sample_groups=gate_sample_groups,
                            num_sample_tiles=gate_sample_tiles,count_partials=gate_partials,use_relu_trick=use_relu_trick,
                            margin=0.04,bypass_thresh=bypass_thresh,s1_cost_l1=small_s1_euc,
                            s1_cost_l2=small_s1_euc,s2_mult=6.5,sampled_planes=small_planes)
                        small_prep = compact_stage(prepare_q_probe, q_fp8,w_2d,self.thresholds,k_fp8,ks_f,samp_ids_buf,small_l1,
                            alternate_l2_gate=small_l2,num_slots=small_slots,num_neg_dirs=1,use_relu_trick=use_relu_trick,
                            q_probe_out=small_q,w_probe_out=small_w,guard_out=guard_buf,scratch_out=scratch_buf,coeff_out=coeff_buf)
                    small = dict(
                        eight=gather_eight, gather=small_gather, large_only=large_only, small_only=small_mode,
                        check=small_check,
                        choose=compact_stage(select_h32_width,small_mode,small_l1,small_l2,small_stats,
                                                 d_gate_mode,d_gate_w3_l1,d_gate_w3_l2,d_gate_stats,d_gate_f32,
                                                 d_gate_w2, large_only, small_slots),
                        prep=small_prep,
                        probe_base=(kb,k_sn_buf,small_q.view(torch.uint8).view(-1,128),small_w.view(-1),guard_buf),
                        probes=tuple(zip(small_fns,(small_l1,small_l2))))
                    if use_h32_twotier:
                        d_npos_p4a = torch.ones((1,), device=self.dev, dtype=torch.int32)
                        d_need_p4a = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        d_p4a_seed = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_mode = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_l1 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_l2 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_stats = torch.zeros((4,), device=self.dev, dtype=torch.int32)
                        p4a_sm_mode = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_sm_l1 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_sm_l2 = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_sm_stats = torch.zeros((4,), device=self.dev, dtype=torch.int32)
                        p4a_large_only = torch.zeros((1,), device=self.dev, dtype=torch.int32)
                        p4a_f32 = torch.zeros((1,), device=self.dev, dtype=torch.float32)
                        p4a_owners = p4a_owners + (
                            d_npos_p4a, d_need_p4a, d_p4a_seed,
                            p4a_mode, p4a_l1, p4a_l2, p4a_stats,
                            p4a_sm_mode, p4a_sm_l1, p4a_sm_l2, p4a_sm_stats, p4a_large_only, p4a_f32,
                        )
                        # Rebind retained_stage to d_npos_p4a so both Tier-1 Euclid and Tier-2 Phase 4A get fit_samples!
                        retained_stage = compact_stage(
                            prepare_retained_prefix_samples, self.buf, self.starts, self.ends,
                            prefix_mask, samp_ids_buf, d_npos_p4a, fit_samples,
                            num_keys=n, top_k=top_k, banks=self.num_banks, bank_span=self.bank_span,
                        )
                        # Tier-2 metric_fit (~1.5-2.4ms) only pays off on large 1M M>=8192 waves;
                        # disallowing upgrade on shorter/smaller waves yields 0.00ms bypass on Kimi L3.
                        allow_h32_p4a_upgrade = (
                            (m >= 8192 and self.wave_ranges[-1][1] >= 3000)
                            or _env_flag("FLASHINFER_RATCHET_H32_FORCE_UPGRADE", False)
                        )
                        p4a_small_s1 = (0.40 if small_slots == 8 else 0.48) + h32_p4a_fixed_frac
                        p4a_gate_s1 = (
                            {8: 0.40, 12: 0.48, 16: 0.56}.get(probe_slots, 0.56)
                            + h32_p4a_fixed_frac
                        )
                        h32_twotier = dict(
                            d_npos_p4a=d_npos_p4a,
                            d_need_p4a=d_need_p4a,
                            d_p4a_seed=d_p4a_seed,
                            small_mode=small_mode,
                            small_l1=small_l1,
                            small_l2=small_l2,
                            large_only=large_only,
                            run_npos_euc=compact_stage(
                                check_npos_shortcircuit,
                                w_2d, d_gate_mode, d_gate_stats, max_pos_frac=0.65, heads=heads, num_slots=probe_slots,
                            ),
                            run_npos_p4a=compact_stage(
                                check_npos_shortcircuit,
                                w_2d, d_npos_p4a, p4a_stats, max_pos_frac=npos_max_frac, heads=heads, num_slots=probe_slots,
                            ),
                            run_k_norm_euc=compact_stage(
                                compute_k_scale_norm, k_fp8, ks_f, k_norm_out=k_norm_buf, k_sn_out=k_sn_buf, gate=d_gate_mode,
                            ),
                            run_k_norm_p4a=compact_stage(
                                compute_k_scale_norm_metric, k_fp8, ks_f, c_hi_buf, c_lo_buf, metric_meta_buf,
                                k_norm_out=k_norm_buf, k_sn_out=k_sn_buf, gate=d_p4a_seed,
                            ),
                            run_decide_upgrade=compact_stage(
                                decide_h32_phase4a_upgrade,
                                d_npos_p4a, d_gate_mode, d_gate_stats,
                                small_mode, small_l1, small_l2, large_only, d_gate_w3_l1, d_gate_w3_l2,
                                d_need_p4a, d_p4a_seed, upgrade_phat_thresh=0.045,
                                allow_upgrade=allow_h32_p4a_upgrade,
                            ),
                            run_small_check_p4a=compact_stage(
                                eval_w2_online_gate_dual_l_phase4a,
                                q_fp8, w_2d, self.thresholds, self.starts, self.ends, k_fp8, ks_f, k_norm_buf,
                                samp_ids_buf, gate_row_ids_buf, w2_tiles_256, small_q, small_w, guard_buf, scratch_buf, coeff_buf,
                                cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                                d_p4a_seed, p4a_sm_l1, p4a_sm_l2, p4a_sm_mode, p4a_sm_stats, tmp_stats_l1, tmp_stats_l2,
                                heads=heads, num_slots=small_slots, group_size=4, num_sample_groups=gate_sample_groups,
                                num_sample_tiles=gate_sample_tiles, count_partials=gate_partials, use_relu_trick=use_relu_trick,
                                margin=0.04, bypass_thresh=bypass_thresh, s1_cost_l1=p4a_small_s1,
                                s1_cost_l2=p4a_small_s1, s2_mult=6.5, sampled_planes=small_planes,
                            ),
                            run_w2_gate_p4a=compact_stage(
                                eval_w2_online_gate_dual_l_phase4a,
                                q_fp8, w_2d, self.thresholds, self.starts, self.ends, k_fp8, ks_f, k_norm_buf,
                                fit_samples, gate_row_ids_buf, w2_tiles_256, q_probe_buf, w_probe_buf, guard_buf, scratch_buf, coeff_buf,
                                cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                                d_p4a_seed, p4a_l1, p4a_l2, p4a_mode, p4a_stats, tmp_stats_l1, tmp_stats_l2,
                                heads=heads, num_slots=probe_slots, group_size=4, num_sample_groups=gate_sample_groups,
                                num_sample_tiles=gate_sample_tiles, count_partials=gate_partials, use_relu_trick=use_relu_trick,
                                margin=gate_margin, bypass_thresh=bypass_thresh, s1_cost_l1=p4a_gate_s1,
                                s1_cost_l2=p4a_gate_s1, s2_mult=gate_s2_mult, gate_f32_out=p4a_f32, sampled_planes=sampled_planes,
                            ),
                            run_select_p4a=compact_stage(
                                select_h32_width, p4a_sm_mode, p4a_sm_l1, p4a_sm_l2, p4a_sm_stats,
                                p4a_mode, p4a_l1, p4a_l2, p4a_stats, p4a_f32, d_gate_w2, p4a_large_only, small_slots,
                            ),
                            run_commit_p4a=compact_stage(
                                commit_h32_p4a_gates,
                                d_need_p4a,
                                p4a_mode, p4a_l1, p4a_l2, p4a_stats, p4a_sm_mode, p4a_sm_l1, p4a_sm_l2, p4a_large_only, p4a_f32,
                                d_gate_mode, d_gate_w3_l1, d_gate_w3_l2, d_gate_stats, small_mode, small_l1, small_l2, large_only, d_gate_f32,
                            ),
                            run_small_prep_p4a=compact_stage(
                                prepare_q_probe_phase4a,
                                q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, p4a_sm_l1,
                                cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                                alternate_l2_gate=p4a_sm_l2, num_slots=small_slots, num_neg_dirs=1, use_relu_trick=use_relu_trick,
                                q_probe_out=small_q, w_probe_out=small_w, guard_out=guard_buf, scratch_out=scratch_buf, coeff_out=coeff_buf,
                            ),
                            run_prep_w3_p4a=compact_stage(
                                prepare_q_probe_phase4a,
                                q_fp8, w_2d, self.thresholds, k_fp8, ks_f, fit_samples, p4a_l1,
                                cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                                alternate_l2_gate=p4a_l2, num_slots=probe_slots, num_neg_dirs=1, use_relu_trick=use_relu_trick,
                                q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf, scratch_out=scratch_buf, coeff_out=coeff_buf,
                            ),
                        )

                # Phase 4A H64 Dynamic Wide Arm (S=32, N=256 full UMMA alongside S=20 primary!)
                wide = None
                wide_owners = ()
                if use_phase4a and heads == 64 and h64_wide_slots in (24, 28, 32) and force_mode == 0:
                    wide_q = q_probe_alloc.view(-1)[: m * h64_wide_slots * 128].view(m, h64_wide_slots, 128)
                    wide_w = w_probe_alloc.view(-1)[: m * h64_wide_slots].view(m, h64_wide_slots)
                    wide_mode, wide_l1, wide_l2 = (torch.zeros_like(d_gate_mode) for _ in range(3))
                    wide_stats = torch.zeros_like(d_gate_stats)
                    wide_planes = tuple(
                        buf.new_empty((2, rows) + buf.shape[1:])
                        for buf in (wide_q, wide_w, guard_buf, scratch_buf, coeff_buf)
                    )
                    wide_fns = tuple(
                        compile_fp8_probe_filter(
                            num_heads=64, probe_slots=h64_wide_slots, num_neg_dirs=l,
                            max_smem_tiles=compact_smem_tiles, sms=sms, splits=probe_splits,
                            use_relu_trick=use_relu_trick, pdl=self.pdl, tile_mult=tile_mult_final,
                        )
                        for l in (1, 2)
                    )
                    wide_s1_cost = {24: 0.58, 28: 0.64, 32: 0.68}[h64_wide_slots]
                    wide_owners = (wide_q, wide_w, wide_mode, wide_l1, wide_l2, wide_stats, *wide_planes)
                    wide = dict(
                        slots=h64_wide_slots,
                        mode=wide_mode,
                        l1=wide_l1,
                        l2=wide_l2,
                        stats=wide_stats,
                        check=compact_stage(
                            eval_w2_online_gate_dual_l_phase4a,
                            q_fp8, w_2d, self.thresholds, self.starts, self.ends, k_fp8, ks_f, k_norm_buf,
                            samp_ids_buf, gate_row_ids_buf, w2_tiles_256, wide_q, wide_w, guard_buf, scratch_buf, coeff_buf,
                            cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                            d_gate_mode, wide_l1, wide_l2, wide_mode, wide_stats, tmp_stats_l1, tmp_stats_l2,
                            heads=heads, num_slots=h64_wide_slots, group_size=4,
                            num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                            count_partials=gate_partials, use_relu_trick=use_relu_trick,
                            margin=gate_margin, bypass_thresh=bypass_thresh,
                            s1_cost_l1=wide_s1_cost, s1_cost_l2=wide_s1_cost, s2_mult=gate_s2_mult,
                            sampled_planes=wide_planes,
                            inherit_any=(d_gate_w2 if compact_w2 else None),
                            inherit_l1=(d_gate_w2_l1 if compact_w2 else None),
                            inherit_l2=(d_gate_w2_l2 if compact_w2 else None),
                            inherit_stats=(d_gate_w2_stats if compact_w2 else None),
                        ),
                        choose=compact_stage(
                            select_h64_wide,
                            d_gate_mode, d_gate_w3_l1, d_gate_w3_l2, d_gate_stats,
                            wide_mode, wide_l1, wide_l2, wide_stats,
                            d_gate_f32, d_gate_w2,
                            prim_cost=gate_s1_cost, wide_cost=wide_s1_cost, s2_cost=gate_s2_mult,
                        ),
                        prep=compact_stage(
                            prepare_q_probe_phase4a,
                            q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, wide_l1,
                            cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                            alternate_l2_gate=wide_l2, num_slots=h64_wide_slots, num_neg_dirs=1,
                            use_relu_trick=use_relu_trick,
                            q_probe_out=wide_q, w_probe_out=wide_w, guard_out=guard_buf,
                            scratch_out=scratch_buf, coeff_out=coeff_buf,
                        ),
                        probe_base=(kb, k_sn_buf, wide_q.view(torch.uint8).view(-1, 128), wide_w.view(-1), guard_buf),
                        probes=tuple(zip(wide_fns, (wide_l1, wide_l2))),
                    )

                self._compact_surv_cnt = surv_cnt_buf
                self._compact_bank_cap = surv_cap // num_surv_banks
                self._compact_num_banks = num_surv_banks
                self._compact_w2_enabled = compact_w2
                self._compact_dual_l = dual_l_mode
                self._compact_phase4a = use_phase4a
                self._compact_h32_twotier = h32_twotier
                self._compact_d_gate_w2 = d_gate_w2
                self._compact_d_gate_w2_stats = d_gate_w2_stats
                self._compact_d_gate_w3_l1 = d_gate_w3_l1
                self._compact_d_gate_w3_l2 = d_gate_w3_l2
                self._compact_final_chunks = final_chunks
                self._compact_tm_final = compact_tm_final
                self._compact_owners = (
                    q_fp8, k_fp8, w_2d, wf_compact, k_norm_buf, k_sn_buf, q_probe_buf, w_probe_buf,
                    guard_buf, scratch_buf, coeff_buf, d_gate_mode, d_gate_w2,
                    d_gate_w2_l1, d_gate_w2_l2, d_gate_w3_l1, d_gate_w3_l2,
                    d_gate_stats, d_gate_w2_stats, tmp_stats_l1, tmp_stats_l2,
                    samp_ids_buf, gate_row_ids_buf, w1_tiles_256, w2_tiles_256, qp_u8_2d, wp_1d,
                    surv_ids_buf, surv_cnt_buf, next_qb_buf,
                    *final_chunks, *p4a_owners, *wide_owners,
                )

                w3_q, w3_w = qp_u8_2d, wp_1d
                pack_slots_stage = None
                if slot_major:
                    from .ratchet_probe_prep import pack_h32_probe_slots

                    padded_rows = ((m + 3) // 4) * 4
                    w3_q = qp_u8_2d.new_empty((padded_rows * probe_slots, 128))
                    w3_w = wp_1d.new_empty((padded_rows * probe_slots,))
                    pack_slots_stage = compact_stage(
                        pack_h32_probe_slots, q_probe_buf, w_probe_buf, w3_q, w3_w,
                        d_gate_w3_l1, d_gate_w3_l2,
                    )

                if use_phase4a and not use_h32_twotier:
                    run_k_norm_stage = compact_stage(
                        compute_k_scale_norm_metric,
                        k_fp8, ks_f, c_hi_buf, c_lo_buf, metric_meta_buf,
                        k_norm_out=k_norm_buf, k_sn_out=k_sn_buf,
                        gate=d_gate_mode if heads == 32 else None,
                    )
                    run_w1_dual_gate_stage = compact_stage(
                        eval_w2_online_gate_dual_l_phase4a,
                        q_fp8, w_2d, self.thresholds, self.starts, self.ends,
                        k_fp8, ks_f, k_norm_buf, samp_ids_buf, gate_row_ids_buf, w1_tiles_256,
                        q_probe_buf, w_probe_buf, guard_buf, scratch_buf, coeff_buf,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        d_gate_mode, d_gate_w2_l1, d_gate_w2_l2, d_gate_w2, d_gate_w2_stats,
                        tmp_stats_l1, tmp_stats_l2,
                        heads=heads, num_slots=probe_slots, group_size=4,
                        num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                        count_partials=gate_partials,
                        use_relu_trick=use_relu_trick, margin=gate_margin, bypass_thresh=bypass_thresh,
                        s1_cost_l1=gate_s1_cost, s1_cost_l2=gate_s1_cost, s2_mult=gate_s2_mult,
                        gate_f32_out=d_gate_w2_f32, sampled_planes=sampled_planes,
                    )
                    run_w2_dual_gate_stage = compact_stage(
                        eval_w2_online_gate_dual_l_phase4a,
                        q_fp8, w_2d, self.thresholds, self.starts, self.ends,
                        k_fp8, ks_f, k_norm_buf, fit_samples, gate_row_ids_buf, w2_tiles_256,
                        q_probe_buf, w_probe_buf, guard_buf, scratch_buf, coeff_buf,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        d_gate_mode, d_gate_w3_l1, d_gate_w3_l2, d_gate_mode, d_gate_stats,
                        tmp_stats_l1, tmp_stats_l2,
                        heads=heads, num_slots=probe_slots, group_size=4,
                        num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                        count_partials=gate_partials,
                        use_relu_trick=use_relu_trick, margin=gate_margin, bypass_thresh=bypass_thresh,
                        s1_cost_l1=gate_s1_cost, s1_cost_l2=gate_s1_cost, s2_mult=gate_s2_mult,
                        gate_f32_out=d_gate_f32, sampled_planes=sampled_planes, reuse_samples=compact_w2,
                        inherit_any=(d_gate_w2 if compact_w2 else None),
                        inherit_l1=(d_gate_w2_l1 if compact_w2 else None),
                        inherit_l2=(d_gate_w2_l2 if compact_w2 else None),
                        inherit_stats=(d_gate_w2_stats if compact_w2 else None),
                    )
                    run_prep_w2_full_dual_stage = compact_stage(
                        prepare_q_probe_phase4a,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, d_gate_w2_l1,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        alternate_l2_gate=d_gate_w2_l2, num_slots=probe_slots, num_neg_dirs=1,
                        use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                    )
                    run_prep_w3_full_dual_stage = compact_stage(
                        prepare_q_probe_phase4a,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, fit_samples, d_gate_w3_l1,
                        cinv_hi_t_buf, cinv_lo_t_buf, cinv_f32_buf, metric_meta_buf,
                        alternate_l2_gate=d_gate_w3_l2, num_slots=probe_slots, num_neg_dirs=1,
                        use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                        skip_if_gate_nonzero=(d_gate_w2 if compact_w2 else None),
                    )
                else:
                    run_k_norm_stage = compact_stage(compute_k_scale_norm,
                        k_fp8, ks_f, k_norm_out=k_norm_buf, k_sn_out=k_sn_buf,
                        gate=d_gate_mode if heads == 32 else None
                    )
                    run_w1_dual_gate_stage = compact_stage(eval_w2_online_gate_dual_l,
                        q_fp8, w_2d, self.thresholds, self.starts, self.ends,
                        k_fp8, ks_f, k_norm_buf, samp_ids_buf, gate_row_ids_buf, w1_tiles_256,
                        q_probe_buf, w_probe_buf, guard_buf, scratch_buf, coeff_buf,
                        d_gate_mode, d_gate_w2_l1, d_gate_w2_l2, d_gate_w2, d_gate_w2_stats,
                        tmp_stats_l1, tmp_stats_l2,
                        heads=heads, num_slots=probe_slots, group_size=4,
                        num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                        count_partials=gate_partials,
                        use_relu_trick=use_relu_trick, margin=gate_margin, bypass_thresh=bypass_thresh,
                        s1_cost_l1=gate_s1_cost, s1_cost_l2=gate_s1_cost, s2_mult=gate_s2_mult,
                        gate_f32_out=d_gate_w2_f32, sampled_planes=sampled_planes,
                    )
                    run_w2_dual_gate_stage = compact_stage(eval_w2_online_gate_dual_l,
                        q_fp8, w_2d, self.thresholds, self.starts, self.ends,
                        k_fp8, ks_f, k_norm_buf, fit_samples, gate_row_ids_buf, w2_tiles_256,
                        q_probe_buf, w_probe_buf, guard_buf, scratch_buf, coeff_buf,
                        d_gate_mode, d_gate_w3_l1, d_gate_w3_l2, d_gate_mode, d_gate_stats,
                        tmp_stats_l1, tmp_stats_l2,
                        heads=heads, num_slots=probe_slots, group_size=4,
                        num_sample_groups=gate_sample_groups, num_sample_tiles=gate_sample_tiles,
                        count_partials=gate_partials,
                        use_relu_trick=use_relu_trick, margin=gate_margin, bypass_thresh=bypass_thresh,
                        s1_cost_l1=gate_s1_cost, s1_cost_l2=gate_s1_cost, s2_mult=gate_s2_mult,
                        gate_f32_out=d_gate_f32, sampled_planes=sampled_planes, reuse_samples=compact_w2,
                        inherit_any=(d_gate_w2 if compact_w2 else None),
                        inherit_l1=(d_gate_w2_l1 if compact_w2 else None),
                        inherit_l2=(d_gate_w2_l2 if compact_w2 else None),
                        inherit_stats=(d_gate_w2_stats if compact_w2 else None),
                    )
                    run_prep_w2_full_dual_stage = compact_stage(prepare_q_probe,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, d_gate_w2_l1,
                        alternate_l2_gate=d_gate_w2_l2, num_slots=probe_slots, num_neg_dirs=1, use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                    )
                    run_prep_w3_full_dual_stage = compact_stage(prepare_q_probe,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, fit_samples, d_gate_w3_l1,
                        alternate_l2_gate=d_gate_w3_l2, num_slots=probe_slots, num_neg_dirs=1, use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                        skip_if_gate_nonzero=(d_gate_w2 if compact_w2 else None),
                    )

                compact_ctx = dict(
                    arch="twopass",
                    small=small,
                    wide=wide,
                    h32_twotier=h32_twotier,
                    run_metric_fit=run_metric_fit,
                    pack_slots_stage=pack_slots_stage,
                    w3_probe_base=(kb, k_sn_buf, w3_q, w3_w, guard_buf),
                    compact_w2=compact_w2,
                    dual_l_mode=dual_l_mode,
                    run_k_norm=run_k_norm_stage,
                    run_npos=compact_stage(check_npos_shortcircuit,
                        w_2d, d_gate_mode, d_gate_stats, max_pos_frac=npos_max_frac, heads=heads, num_slots=probe_slots
                    ),
                    run_prep_samp=compact_stage(prepare_q_probe,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, d_gate_mode,
                        num_slots=probe_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                        row_ids=gate_row_ids_buf,
                    ),
                    run_prep_w2_full=compact_stage(prepare_q_probe,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, d_gate_w2,
                        num_slots=probe_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                    ),
                    run_prep_w3_full=compact_stage(prepare_q_probe,
                        q_fp8, w_2d, self.thresholds, k_fp8, ks_f, samp_ids_buf, d_gate_mode,
                        num_slots=probe_slots, num_neg_dirs=num_neg_dirs, use_relu_trick=use_relu_trick,
                        q_probe_out=q_probe_buf, w_probe_out=w_probe_buf, guard_out=guard_buf,
                        scratch_out=scratch_buf, coeff_out=coeff_buf,
                        skip_if_gate_nonzero=(d_gate_w2 if compact_w2 else None),
                    ),
                    run_w1_dual_gate=run_w1_dual_gate_stage,
                    retained_stage=retained_stage,
                    run_w2_dual_gate=run_w2_dual_gate_stage,
                    run_prep_w2_full_dual=run_prep_w2_full_dual_stage,
                    run_prep_w3_full_dual=run_prep_w3_full_dual_stage,
                    run_w1_gate=compact_stage(eval_w2_online_gate,
                        q_probe_buf, w_probe_buf, guard_buf, self.thresholds, self.starts, self.ends,
                        k_fp8, ks_f, k_norm_buf, w1_tiles_256, d_gate_mode, d_gate_w2_stats,
                        heads=heads, num_slots=probe_slots, num_neg_dirs=num_neg_dirs, group_size=4,
                        use_relu_trick=use_relu_trick, margin=gate_margin, bypass_thresh=bypass_thresh,
                        gate_f32_out=d_gate_w2_f32,
                        s1_cost_override=gate_s1_cost,
                        s2_mult_override=gate_s2_mult,
                        dst_gate_mode=d_gate_w2,
                    ),
                    run_w2_gate=compact_stage(eval_w2_online_gate,
                        q_probe_buf, w_probe_buf, guard_buf, self.thresholds, self.starts, self.ends,
                        k_fp8, ks_f, k_norm_buf, w2_tiles_256, d_gate_mode, d_gate_stats,
                        heads=heads, num_slots=probe_slots, num_neg_dirs=num_neg_dirs, group_size=4,
                        use_relu_trick=use_relu_trick, margin=gate_margin, bypass_thresh=bypass_thresh,
                        gate_f32_out=d_gate_f32,
                        s1_cost_override=gate_s1_cost,
                        s2_mult_override=gate_s2_mult,
                    ),
                    final_chunks=final_chunks,
                    dense_fb_chunks=dense_fb_chunks,
                    run_zero_surv=compact_stage(torch.Tensor.zero_, gather_counters),
                    probe_base=(kb, k_sn_buf, qp_u8_2d, wp_1d, guard_buf),
                    gather_base=(kb, ks_f, qb_2d, wf_compact),
                    surv_ids=surv_ids_buf,
                    surv_cnt=surv_cnt_buf,
                    next_qb=next_qb_buf,
                    d_gate_mode=d_gate_mode,
                    d_gate_w2=d_gate_w2,
                    d_gate_w2_l1=d_gate_w2_l1,
                    d_gate_w2_l2=d_gate_w2_l2,
                    d_gate_w3_l1=d_gate_w3_l1,
                    d_gate_w3_l2=d_gate_w3_l2,
                    k2_probe_fn=k2_probe_fn,
                    k2_probe_l1_fn=k2_probe_l1_fn,
                    k2_probe_l2_fn=k2_probe_l2_fn,
                    k2_gather_fn=k2_gather_fn,
                    k2_gather_resume_fn=k2_gather_resume_fn,
                    k2_dense_fb_fn=k2_dense_fb_fn,
                    k2_dense_fb_resume_fn=k2_dense_fb_resume_fn,
                    k2_w2_probe_fn=k2_w2_probe_fn,
                    k2_w2_probe_l1_fn=k2_w2_probe_l1_fn,
                    k2_w2_probe_l2_fn=k2_w2_probe_l2_fn,
                    k2_w2_gather_fn=k2_w2_gather_fn,
                    k2_w2_dense_fb_fn=k2_w2_dense_fb_fn,
                )

        self.stages = [
            ("setup", KernelLaunch(setup_fn, testing.JitArguments(*setup_args), self.thresholds)),
        ]
        if compact_ctx is not None:
            if compact_ctx.get("h32_twotier") is not None:
                tt = compact_ctx["h32_twotier"]
                self.stages.append(("npos_gate", tt["run_npos_euc"]))
                self.stages.append(("npos_gate_p4a", tt["run_npos_p4a"]))
            elif compact_ctx.get("run_metric_fit") is not None:
                self.stages.append(("npos_gate", compact_ctx["run_npos"]))
                self.stages.append(("metric_fit", compact_ctx["run_metric_fit"]))
                self.stages.append(("k_norm", compact_ctx["run_k_norm"]))
            else:
                prep_stages = ("npos_gate", "k_norm") if heads == 32 else ("k_norm", "npos_gate")
                for name in prep_stages:
                    runner = compact_ctx["run_npos" if name == "npos_gate" else "run_k_norm"]
                    self.stages.append((name, runner))
        self.stages.extend([
            ("W0_K2", KernelLaunch(k2_w0_fn, testing.JitArguments(*k2_w0_args), self.buf_0)),
            ("W0_K3", KernelLaunch(k3_w0_fn, testing.JitArguments(*k3_w0_args), self.buf)),
        ])
        if k3_w0_fb_fn is not None:
            self.stages.append(
                ("W0_K3_fb", KernelLaunch(k3_w0_fb_fn, testing.JitArguments(*k3_w0_fb_args), self.buf))
            )
        cc, nc = self.counts_a, self.counts_b
        for wi in range(1, len(self.waves)):
            wt = self.waves[wi]
            use_st_k2 = wi >= self.supertile_from_wave
            is_last = wi == len(self.waves) - 1
            is_prev_w2 = (
                compact_ctx is not None
                and compact_ctx.get("compact_w2", False)
                and (wi == len(self.waves) - 2)
            )
            if is_prev_w2:
                if compact_ctx.get("dual_l_mode", False):
                    self.stages.append(("w1_gate", compact_ctx["run_w1_dual_gate"]))
                    self.stages.append(("q_probe_prep_w2_full_dual", compact_ctx["run_prep_w2_full_dual"]))
                    self.stages.append((
                        f"W{wi}_K2_zero",
                        compact_ctx["run_zero_surv"],
                    ))
                    self.stages.append((
                        f"W{wi}_K2_probe_l1",
                        KernelLaunch(
                            compact_ctx["k2_w2_probe_l1_fn"],
                            testing.JitArguments(
                                *compact_ctx["probe_base"],
                                self.starts, self.ends, self._thresh_storage, wt,
                                compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                compact_ctx["d_gate_w2_l1"], m, n,
                            ),
                            compact_ctx["surv_cnt"],
                        ),
                    ))
                    self.stages.append((
                        f"W{wi}_K2_probe_l2",
                        KernelLaunch(
                            compact_ctx["k2_w2_probe_l2_fn"],
                            testing.JitArguments(
                                *compact_ctx["probe_base"],
                                self.starts, self.ends, self._thresh_storage, wt,
                                compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                compact_ctx["d_gate_w2_l2"], m, n,
                            ),
                            compact_ctx["surv_cnt"],
                        ),
                    ))
                else:
                    self.stages.append(("q_probe_prep_w1_samp", compact_ctx["run_prep_samp"]))
                    self.stages.append(("w1_gate", compact_ctx["run_w1_gate"]))
                    self.stages.append(("q_probe_prep_w2_full", compact_ctx["run_prep_w2_full"]))
                    self.stages.append((
                        f"W{wi}_K2_zero",
                        compact_ctx["run_zero_surv"],
                    ))
                    self.stages.append((
                        f"W{wi}_K2_probe",
                        KernelLaunch(
                            compact_ctx["k2_w2_probe_fn"],
                            testing.JitArguments(
                                *compact_ctx["probe_base"],
                                self.starts, self.ends, self._thresh_storage, wt,
                                compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                compact_ctx["d_gate_w2"], m, n,
                            ),
                            compact_ctx["surv_cnt"],
                        ),
                    ))
                self.stages.append((
                    f"W{wi}_K2_gather",
                    KernelLaunch(
                        compact_ctx["k2_w2_gather_fn"],
                        testing.JitArguments(
                            *compact_ctx["gather_base"],
                            self.starts, self.ends, self._thresh_storage, cc, self.buf,
                            wt, compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                            compact_ctx["next_qb"], compact_ctx["d_gate_w2"], m, n,
                        ),
                        self.buf,
                    ),
                ))
                self.stages.append((
                    f"W{wi}_K2_dense_fb",
                    KernelLaunch(
                        compact_ctx["k2_w2_dense_fb_fn"],
                        testing.JitArguments(
                            *gemm_base, self.dummy_dense, self.starts, self.ends,
                            self._thresh_storage, cc, self.buf, wt, m, n,
                        ),
                        self.buf,
                    ),
                ))
            elif is_last and compact_ctx is not None:
                if compact_ctx["arch"] == "singlepass":
                    self.stages.append(("q_probe_prep", compact_ctx["run_prep"]))
                    self.stages.append(("w2_gate", compact_ctx["run_w2_gate"]))
                elif compact_ctx.get("dual_l_mode", False):
                    small = compact_ctx.get("small")
                    wide = compact_ctx.get("wide")
                    tt = compact_ctx.get("h32_twotier")
                    if tt is not None:
                        retained_stage = compact_ctx.get("retained_stage")
                        if retained_stage is not None:
                            self.stages.append(("w2_gate_seed_ids", retained_stage))
                        self.stages.append(("k_norm_euc", tt["run_k_norm_euc"]))
                        self.stages.append(("w2_gate_small", small["check"]))
                        self.stages.append(("w2_gate", compact_ctx["run_w2_dual_gate"]))
                        self.stages.append(("select_probe_width", small["choose"]))
                        self.stages.append(("q_probe_prep_small", small["prep"]))
                        self.stages.append(("q_probe_prep_w3_full_dual", compact_ctx["run_prep_w3_full_dual"]))
                        self.stages.append(("decide_p4a_upgrade", tt["run_decide_upgrade"]))
                        self.stages.append(("metric_fit", compact_ctx["run_metric_fit"]))
                        self.stages.append(("k_norm", tt["run_k_norm_p4a"]))
                        self.stages.append(("w2_gate_small_p4a", tt["run_small_check_p4a"]))
                        self.stages.append(("w2_gate_p4a", tt["run_w2_gate_p4a"]))
                        self.stages.append(("select_probe_width_p4a", tt["run_select_p4a"]))
                        self.stages.append(("commit_p4a_gates", tt["run_commit_p4a"]))
                        self.stages.append(("q_probe_prep_small_p4a", tt["run_small_prep_p4a"]))
                        self.stages.append(("q_probe_prep_w3_p4a", tt["run_prep_w3_p4a"]))
                    else:
                        if small is not None:
                            self.stages.append(("w2_gate_small", small["check"]))
                        if wide is not None:
                            self.stages.append(("w2_gate_wide", wide["check"]))
                        retained_stage = compact_ctx.get("retained_stage")
                        if retained_stage is not None:
                            self.stages.append(("w2_gate_seed_ids", retained_stage))
                        self.stages.append(("w2_gate", compact_ctx["run_w2_dual_gate"]))
                        if small is not None:
                            self.stages.append(("select_probe_width", small["choose"]))
                            self.stages.append(("q_probe_prep_small", small["prep"]))
                        if wide is not None:
                            self.stages.append(("select_probe_width_h64", wide["choose"]))
                            self.stages.append(("q_probe_prep_wide", wide["prep"]))
                        self.stages.append(("q_probe_prep_w3_full_dual", compact_ctx["run_prep_w3_full_dual"]))
                elif compact_ctx.get("compact_w2", False):
                    # Reuse the 128 sampled rows already prepared before W2 (w2_gate uses live tau_W2!)
                    self.stages.append(("w2_gate", compact_ctx["run_w2_gate"]))
                    self.stages.append(("q_probe_prep_w3_full", compact_ctx["run_prep_w3_full"]))
                else:
                    self.stages.append(("q_probe_prep_samp", compact_ctx["run_prep_samp"]))
                    self.stages.append(("w2_gate", compact_ctx["run_w2_gate"]))
                    self.stages.append(("q_probe_prep_full", compact_ctx["run_prep_w3_full"]))
                if compact_ctx.get("pack_slots_stage") is not None:
                    self.stages.append(("w3_pack_slots", compact_ctx["pack_slots_stage"]))
                chunks = compact_ctx.get("final_chunks", self.final_wave_chunks)
                for ci, ch in enumerate(chunks):
                    sfx = chr(ord("a") + ci) if len(chunks) > 1 else ""
                    d_fn = compact_ctx["k2_dense_fb_fn"] if ci == 0 else compact_ctx["k2_dense_fb_resume_fn"]
                    if compact_ctx["arch"] == "singlepass":
                        c_fn = compact_ctx["k2_compact_fn"] if ci == 0 else compact_ctx["k2_compact_resume_fn"]
                        self.stages.append((
                            f"W{wi}{sfx}_K2_compact",
                            KernelLaunch(
                                c_fn,
                                testing.JitArguments(
                                    *compact_ctx["compact_base"],
                                    self.starts, self.ends, self._thresh_storage, cc, self.buf,
                                    ch, compact_ctx["d_gate_mode"], m, n,
                                ),
                                self.buf,
                            ),
                        ))
                    else:
                        g_fn = compact_ctx["k2_gather_fn"] if ci == 0 else compact_ctx["k2_gather_resume_fn"]
                        self.stages.append((
                            f"W{wi}{sfx}_K2_zero",
                            compact_ctx["run_zero_surv"],
                        ))
                        if compact_ctx.get("dual_l_mode", False):
                            if compact_ctx.get("small") is not None:
                                small = compact_ctx["small"]
                                for l, (small_fn, small_gate) in enumerate(small["probes"], 1):
                                    self.stages.append((f"W{wi}{sfx}_K2_probe_small_l{l}",KernelLaunch(
                                        small_fn, testing.JitArguments(*small["probe_base"],self.starts,self.ends,
                                        self._thresh_storage,ch,compact_ctx["surv_ids"],compact_ctx["surv_cnt"],
                                        small_gate,m,n),compact_ctx["surv_cnt"])))
                            if compact_ctx.get("wide") is not None:
                                wide = compact_ctx["wide"]
                                for l, (wide_fn, wide_gate) in enumerate(wide["probes"], 1):
                                    self.stages.append((f"W{wi}{sfx}_K2_probe_wide_l{l}", KernelLaunch(
                                        wide_fn, testing.JitArguments(*wide["probe_base"], self.starts, self.ends,
                                        self._thresh_storage, ch, compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                        wide_gate, m, n), compact_ctx["surv_cnt"])))
                            self.stages.append((
                                f"W{wi}{sfx}_K2_probe_l1",
                                KernelLaunch(
                                    compact_ctx["k2_probe_l1_fn"],
                                    testing.JitArguments(
                                        *compact_ctx["w3_probe_base"],
                                        self.starts, self.ends, self._thresh_storage, ch,
                                        compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                        compact_ctx["d_gate_w3_l1"], m, n,
                                    ),
                                    compact_ctx["surv_cnt"],
                                ),
                            ))
                            self.stages.append((
                                f"W{wi}{sfx}_K2_probe_l2",
                                KernelLaunch(
                                    compact_ctx["k2_probe_l2_fn"],
                                    testing.JitArguments(
                                        *compact_ctx["w3_probe_base"],
                                        self.starts, self.ends, self._thresh_storage, ch,
                                        compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                        compact_ctx["d_gate_w3_l2"], m, n,
                                    ),
                                    compact_ctx["surv_cnt"],
                                ),
                            ))
                        else:
                            self.stages.append((
                                f"W{wi}{sfx}_K2_probe",
                                KernelLaunch(
                                    compact_ctx["k2_probe_fn"],
                                    testing.JitArguments(
                                        *compact_ctx["w3_probe_base"],
                                        self.starts, self.ends, self._thresh_storage, ch,
                                        compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                        compact_ctx["d_gate_mode"], m, n,
                                    ),
                                    compact_ctx["surv_cnt"],
                                ),
                            ))
                        gather_gate = compact_ctx["d_gate_mode"]
                        small = compact_ctx.get("small")
                        if small is not None and small["eight"]:
                            gather_gate = small["large_only"]
                            self.stages.append((f"W{wi}{sfx}_K2_gather8", KernelLaunch(
                                small["gather"][ci!=0], testing.JitArguments(*compact_ctx["gather_base"],
                                    self.starts,self.ends,self._thresh_storage,cc,self.buf,ch,
                                    compact_ctx["surv_ids"],compact_ctx["surv_cnt"],compact_ctx["next_qb"],
                                    small["small_only"],m,n),self.buf)))
                        self.stages.append((
                            f"W{wi}{sfx}_K2_gather",
                            KernelLaunch(
                                g_fn,
                                testing.JitArguments(
                                    *compact_ctx["gather_base"],
                                    self.starts, self.ends, self._thresh_storage, cc, self.buf,
                                    ch, compact_ctx["surv_ids"], compact_ctx["surv_cnt"],
                                    compact_ctx["next_qb"], gather_gate, m, n,
                                ),
                                self.buf,
                            ),
                        ))
                    if heads != 32:
                        self.stages.append((
                            f"W{wi}{sfx}_K2_dense_fb",
                            KernelLaunch(
                                d_fn,
                                testing.JitArguments(
                                    *gemm_base, self.dummy_dense, self.starts, self.ends,
                                    self._thresh_storage, cc, self.buf, ch, m, n,
                                ),
                                self.buf,
                            ),
                        ))
                if heads == 32:
                    fb_chunks = compact_ctx.get("dense_fb_chunks", [wt])
                    for dci, dch in enumerate(fb_chunks):
                        dsfx = chr(ord("a") + dci) if len(fb_chunks) > 1 else ""
                        d_fn = (
                            compact_ctx["k2_dense_fb_fn"]
                            if dci == 0
                            else compact_ctx["k2_dense_fb_resume_fn"]
                        )
                        self.stages.append((
                            f"W{wi}{dsfx}_K2_dense_fb",
                            KernelLaunch(
                                d_fn,
                                testing.JitArguments(
                                    *gemm_base, self.dummy_dense, self.starts, self.ends,
                                    self._thresh_storage, cc, self.buf, dch, m, n,
                                ),
                                self.buf,
                            ),
                        ))
            elif is_last and len(self.final_wave_chunks) > 1:
                for ci, ch in enumerate(self.final_wave_chunks):
                    sfx = chr(ord("a") + ci)
                    k2_ch_fn = (k2_final_fn if use_st_k2 else k2_filt_fn) if ci == 0 else k2_final_resume_fn
                    self.stages.append((
                        f"W{wi}{sfx}_K2",
                        KernelLaunch(k2_ch_fn, testing.JitArguments(*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, cc, self.buf, ch, m, n), self.buf),
                    ))
            else:
                k2_wave_fn = (
                    k2_final_fn
                    if use_st_k2
                    else (
                        k2_w2_fn
                        if (wi == len(self.waves) - 2 and self.w2_tile_mult > 1)
                        else k2_filt_fn
                    )
                )
                self.stages.append((
                    f"W{wi}_K2",
                    KernelLaunch(k2_wave_fn, testing.JitArguments(*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, cc, self.buf, wt, m, n), self.buf),
                ))
            if wi < len(self.waves) - 1:
                is_jw = wi in self.jump_cfgs
                prev_jw = (wi - 1) in self.jump_cfgs
                j_rcfg, j_ccfg = self.jump_cfgs.get(wi, (0, 0))
                k3_fn = (
                    (k3_jump_prev_fn if prev_jw else k3_jump_fn)
                    if is_jw
                    else (k3_merge_prev_fn if prev_jw else k3_merge_fn)
                )
                self.stages.append((
                    f"W{wi}_K3",
                    KernelLaunch(
                        k3_fn,
                        testing.JitArguments(
                            self.buf,
                            cc,
                            self.starts,
                            self.ends,
                            self.buf,
                            self.thresholds,
                            self.samples,
                            self.dummy_queue,
                            nc,
                            cutlass.Int32(j_rcfg),
                            cutlass.Int32(j_ccfg),
                            cutlass.Int32(
                                sum(c for _, c in self.wave_ranges[: wi + 1])
                            ),
                        ),
                        self.buf,
                    ),
                ))
                cc, nc = nc, cc
            else:
                self.stages.append((
                    f"W{wi}_K3",
                    KernelLaunch(k3_final_fn, testing.JitArguments(self.buf, cc, self.starts, self.ends, self.output, self.thresholds, self.samples, self.recovery_queue), self.output),
                ))
        self.stages.append(("K4", KernelLaunch(k4_fn, testing.JitArguments(*k4_tensors, m, n), self.output)))

    def run(self, candidate_k_block_ids=None):
        conditional = (
            self.use_smem_compact
            and getattr(self, "_compact_dual_l", False)
            and not self._compact_w2_enabled
            and hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node")
            and hasattr(torch.cuda.CUDAGraph, "get_currently_capturing_graph")
        )
        graph = None
        if conditional and torch.cuda.is_current_stream_capturing():
            # A caller may capture through the CUDA driver outside PyTorch.
            try:
                graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            except RuntimeError:
                pass
        if graph is not None:
            names = [name for name, _ in self.stages]
            last = f"W{len(self.waves) - 1}"
            stop = names.index(last + "_K3")
            tt = getattr(self, "_compact_h32_twotier", None)
            if tt is not None:
                # Two-Tier Euclid-First CUDA Graph Conditional Routing for H=32 (minimal 3 conditional nodes):
                #   Cond 1 (Euclid): k_norm + seed + gate + prep (zero metric_fit on Kimi L47/L91, GLM-5.3!)
                #   Cond 2 (Phase 4A): seed + metric_fit + metric k_norm + gate + prep (runs ONLY if Euclid needs upgrade!)
                #   Cond 3 (Shared W3): pack + probe + gather iff either Tier 1 or Tier 2 activated!
                idx_seed = names.index("w2_gate_seed_ids")
                idx_euc0 = names.index("k_norm_euc")
                idx_euc_prep = names.index("q_probe_prep_small")
                idx_dec = names.index("decide_p4a_upgrade")
                idx_p4a0 = names.index("metric_fit")
                idx_w3 = names.index("w3_pack_slots")
                for _, stage in self.stages[:idx_seed]:
                    stage.run(candidate_k_block_ids)
                # Reset live gate flags cleanly for every graph replay
                self._thresh_storage[self._dense_gate_offset : self._dense_gate_offset + 1].zero_()
                self._compact_d_gate_stats[:2].zero_()
                tt["small_mode"].zero_()
                tt["small_l1"].zero_()
                tt["small_l2"].zero_()
                tt["large_only"].zero_()
                self._compact_d_gate_w3_l1.zero_()
                self._compact_d_gate_w3_l2.zero_()
                # Cond 1a: Tier-1 fast Euclid gate iff n_pos <= 0.65
                graph.begin_capture_to_if_node((self._compact_d_gate_mode != 0).reshape(()))
                try:
                    self.stages[idx_seed][1].run(candidate_k_block_ids)
                    for _, stage in self.stages[idx_euc0:idx_euc_prep]:
                        stage.run(candidate_k_block_ids)
                finally:
                    graph.end_capture_to_conditional_node()
                # Cond 1b: Tier-1 full prep iff Euclid gate actually activated
                graph.begin_capture_to_if_node((self._compact_d_gate_mode != 0).reshape(()))
                try:
                    for _, stage in self.stages[idx_euc_prep:idx_dec]:
                        stage.run(candidate_k_block_ids)
                finally:
                    graph.end_capture_to_conditional_node()
                # 1-thread upgrade decision (sets d_need_p4a = 1 iff allow_upgrade & n_pos<=0.78 & (bypass or p_hat>=4.5%))
                self.stages[idx_dec][1].run(candidate_k_block_ids)
                # Cond 2: Tier-2 Phase 4A (seed + metric_fit + metric k_norm + gate + prep) iff d_need_p4a != 0
                graph.begin_capture_to_if_node((tt["d_need_p4a"] != 0).reshape(()))
                try:
                    self.stages[idx_seed][1].run(candidate_k_block_ids)
                    for _, stage in self.stages[idx_p4a0:idx_w3]:
                        stage.run(candidate_k_block_ids)
                finally:
                    graph.end_capture_to_conditional_node()
                # Cond 3: Shared W3 probe + gather iff either Tier 1 or Tier 2 activated!
                graph.begin_capture_to_if_node((self._compact_d_gate_mode != 0).reshape(()))
                try:
                    for name, stage in self.stages[idx_w3:stop]:
                        if not name.endswith("_K2_dense_fb"):
                            stage.run(candidate_k_block_ids)
                finally:
                    graph.end_capture_to_conditional_node()
                for name, stage in self.stages[idx_w3:stop]:
                    if name.endswith("_K2_dense_fb"):
                        stage.run(candidate_k_block_ids)
                for _, stage in self.stages[stop:]:
                    stage.run(candidate_k_block_ids)
                return self.output
            start = min(idx for idx, name in enumerate(names) if name.startswith("w2_gate"))
            cond_prep = [
                self.stages[i][1]
                for i in range(start)
                if names[i] in ("metric_fit", "k_norm")
            ]
            for i, (name, stage) in enumerate(self.stages[:start]):
                if name not in ("metric_fit", "k_norm"):
                    stage.run(candidate_k_block_ids)
            # Split gate evaluation (Cond 1) from post-gate execution (Cond 2) so a
            # dynamic gate bypass skips deferred k_norm, full probe prep, zero, probe, and gather!
            gate_end = start
            while gate_end < stop and (
                names[gate_end].startswith("w2_gate")
                or names[gate_end].startswith("select_probe_width")
            ):
                gate_end += 1
            # n_pos can bypass the complete group, even after an active replay.
            self._thresh_storage[self._dense_gate_offset:self._dense_gate_offset+1].zero_()
            self._compact_d_gate_stats[:2].zero_()
            graph.begin_capture_to_if_node((self._compact_d_gate_mode != 0).reshape(()))
            try:
                for pstage in cond_prep:
                    pstage.run(candidate_k_block_ids)
                for name, stage in self.stages[start:gate_end]:
                    stage.run(candidate_k_block_ids)
            finally:
                graph.end_capture_to_conditional_node()
            graph.begin_capture_to_if_node((self._compact_d_gate_mode != 0).reshape(()))
            try:
                for name, stage in self.stages[gate_end:stop]:
                    if not name.endswith("_K2_dense_fb"):
                        stage.run(candidate_k_block_ids)
            finally:
                graph.end_capture_to_conditional_node()
            # Multi-chunk dense fallback resumes each chunk in publication order.
            for name, stage in self.stages[start:stop]:
                if name.endswith("_K2_dense_fb"):
                    stage.run(candidate_k_block_ids)
            for _, stage in self.stages[stop:]:
                stage.run(candidate_k_block_ids)
            return self.output
        if getattr(self, "_compact_h32_twotier", None) is not None:
            tt = self._compact_h32_twotier
            self._thresh_storage[self._dense_gate_offset : self._dense_gate_offset + 1].zero_()
            self._compact_d_gate_stats[:2].zero_()
            tt["small_mode"].zero_()
            tt["small_l1"].zero_()
            tt["small_l2"].zero_()
            tt["large_only"].zero_()
            self._compact_d_gate_w3_l1.zero_()
            self._compact_d_gate_w3_l2.zero_()
        for _, stage in self.stages:
            stage.run(candidate_k_block_ids)
        return self.output
