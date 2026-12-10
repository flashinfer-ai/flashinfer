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


def _geometric_wave_ranges(nt: int, top_k: int, schedule: str = "fast"):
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
        if top_k <= 512:
            if nt <= 320:
                cuts = [16, 64]
            elif nt <= 768:
                # w0=16 fits 100% in K=512 4,096-entry SMEM cache (no GMEM spill)
                cuts = [16, 96]
            elif nt <= 1536:
                cuts = [16, 64, 256]
            elif nt <= 2560:
                # 1M compressed (e.g. DS-V4.1-Flash L2/L8/L14): w0=16 fits 100% in K3 SMEM cache
                cuts = [16, 80, 384]
            else:
                # 1M uncompressed (e.g. DS-V4.1-Flash L20): 5 waves, w0=16 keeps single-buffer
                cuts = [16, 80, 384, 1408]
        elif top_k <= 1024:
            if nt <= 640:
                cuts = [32, 128]
            elif nt <= 1536:
                cuts = [32, 128, 448]
            else:
                cuts = [24, 112, 448, 1536]
        else:
            # w0=32 (8,192 keys) fits 100% in K>=1024 8,192-entry SMEM cache across all lengths.
            # Keep every wave's expansion ratio <= ~5.3x (avoid 6.6x-8x cliff at 256K-384K).
            if nt <= 768:
                cuts = [32, 160]
            elif nt <= 1536:
                cuts = [32, 112, 352]
            elif nt <= 2400:
                cuts = [32, 144, 608]
            else:
                cuts = [32, 160, 768]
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
        num_kv_stages=4,
        max_w_in_reg=32,
        num_epi_subtiles=1,
        math_registers=112,
        store_registers=32,
        full_q_blocks=True,
        weights_prepared=use_relu_trick,
        branchless_publish=False,
        num_q_stages=1,
        glm_mid_kv=True,
        glm_dual_kv=True,
        glm_pair_skip_empty=True,
        glm_direct_bounds=True,
        ratchet_max_smem_tiles=max_smem_tiles,
        ratchet_init_cursor=init_cursor,
        ratchet_strict_gt=strict_gt,
        ratchet_w0_dense=w0_dense,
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
):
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
    )
    if heads == 32:
        attrs.update(
            num_epi_subtiles=4 if (pair_queries or flash_epi) else 2,
            glm_skip_empty=True,
            dsv4_aligned_k=True,
            glm_single_q_stage=(top_k == 512),
            num_sms=sms if top_k == 2048 else sms * 2,
        )
        if pair_queries:
            attrs.update(glm_pair_queries=True, q_stage_override=1)
    else:
        # With static_main_loop=True (compile-time _FixedStage barriers), dsv4_alias_kv +
        # dsv4_direct_sync saved ~2.5ms on H64 1M B200 (62.23ms -> 59.65ms).
        attrs.update(
            dsv4_aligned_k=True,
            dsv4_alias_kv=True,
            dsv4_direct_sync=True,
            static_main_loop=True,
        )
        if top_k == 2048 and use_relu_trick:
            attrs.update(dsv4_integer_period=32)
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
        " --ptxas-options=--maxrregcount=96" if heads != 32 else ""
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

        # Threshold + halved-weight contiguous storage (same layout as ThrowawayTopK)
        w_off = (m + 31) // 32 * 32
        self._thresh_storage = torch.empty(w_off + m * heads, device=dev, dtype=torch.float32)
        self.thresholds = self._thresh_storage[:m]
        self.prepared_w_flat = self._thresh_storage[w_off : w_off + m * heads]
        self.weights_flat = weights.contiguous().reshape(-1)
        self.counts_0 = torch.empty(m, device=dev, dtype=torch.int32)
        self.counts_a = torch.empty(m, device=dev, dtype=torch.int32)
        self.counts_b = torch.empty(m, device=dev, dtype=torch.int32)
        self.counts = self.counts_0  # Alias for _CapacitySelectiveTopKPlan compatibility
        self.samples = torch.zeros((m, 288), device=dev, dtype=torch.float32)

        eff_schedule = os.environ.get("FLASHINFER_RATCHET_SCHEDULE") or schedule
        assert eff_schedule in ("fast", "safe_jump", "jump", "legacy")
        if self.deterministic or nt < 512:
            if eff_schedule in ("safe_jump", "jump"):
                eff_schedule = "fast"

        self.schedule = eff_schedule
        self.wave_ranges = _geometric_wave_ranges(nt, top_k, schedule=eff_schedule)
        self.use_jump = eff_schedule in ("safe_jump", "jump")
        self.use_multijump = (
            eff_schedule == "safe_jump"
            and os.environ.get("FLASHINFER_RATCHET_MULTIJUMP", "1") != "0"
        )
        w0_jump_min_k = int(
            os.environ.get("FLASHINFER_RATCHET_W0_JUMP_MIN_K", "2048") or "2048"
        )
        self.w0_jump_cert = (
            os.environ.get("FLASHINFER_RATCHET_W0_JUMP_CERT", "centered")
            .strip()
            .lower()
        )
        if self.w0_jump_cert not in ("centered", "uncentered"):
            raise ValueError(
                f"Unsupported FLASHINFER_RATCHET_W0_JUMP_CERT={self.w0_jump_cert!r}"
            )
        self.use_w0_jump = (
            eff_schedule == "safe_jump"
            and os.environ.get("FLASHINFER_RATCHET_W0_JUMP", "1") != "0"
            and os.environ.get("FLASHINFER_RATCHET_W0K3_FAST", "1") != "0"
            and len(self.wave_ranges) >= 3
            and top_k >= w0_jump_min_k
            and (self.wave_ranges[0][1] * 256) <= (4096 if top_k == 512 else 8192)
        )
        self.jump_cfgs = {}
        if self.use_jump:
            self.jump_wave_idx = len(self.wave_ranges) - 2
            z_cluster = 11.0 if eff_schedule == "safe_jump" else 10.0
            z_emp_env = os.environ.get("FLASHINFER_RATCHET_JUMP_Z_EMP")
            z_emp = (
                float(z_emp_env)
                if z_emp_env is not None
                else (4.0 if eff_schedule == "safe_jump" else 0.0)
            )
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
        # For FP8 when all wave boundaries align to 8 (2,048-key super-tiles = 16 KV-128
        # blocks), keep ALL prefix waves W0..W_{W-2} at fine 256-key granularity (stratified
        # across the full sequence so 16K buried needles & contiguous tie blocks never miss
        # the prefix) and run the giant final wave W_{W-1} at 2,048-key super-tile granularity
        # (hoisted sTiles LDS + 256 KiB contiguous TMA):
        #   - H64: final wave on all aligned configs (W2 super-tile opt-in only via env var).
        #   - H32 (top_k < 2048, i.e. non-pair_queries): final wave when prefix >= 160 tiles
        #     (H32 K=2048 pair_queries stays at tile_mult=1).
        aligned_8 = (
            (not is_mxfp4)
            and (len(self.wave_ranges) >= 2)
            and (nt % 8 == 0)
            and all((s % 8 == 0) and (t % 8 == 0) for s, t in self.wave_ranges)
            and (os.environ.get("FLASHINFER_RATCHET_SUPERTILE", "1") != "0")
        )
        h32_st_on = os.environ.get("FLASHINFER_RATCHET_H32_SUPERTILE", "1") != "0"
        h64_w2_on = os.environ.get("FLASHINFER_RATCHET_H64_W2_SUPERTILE", "0") != "0"
        if aligned_8 and heads == 64:
            if (
                h64_w2_on
                and len(self.wave_ranges) >= 4
                and nt >= 4096
                and sum(t for _, t in self.wave_ranges[:-2]) >= 160
            ):
                self.supertile_from_wave = len(self.wave_ranges) - 2
            else:
                self.supertile_from_wave = len(self.wave_ranges) - 1
        elif (
            aligned_8
            and heads == 32
            and h32_st_on
            and top_k < 2048
            and sum(t for _, t in self.wave_ranges[:-1]) >= 160
        ):
            self.supertile_from_wave = len(self.wave_ranges) - 1
        else:
            self.supertile_from_wave = len(self.wave_ranges)

        self.final_tile_mult = 8 if self.supertile_from_wave < len(self.wave_ranges) else 1
        if self.final_tile_mult == 8:
            st_from = self.supertile_from_wave
            num_super = nt // 8
            prefix_super_n = sum(t for _, t in self.wave_ranges[:st_from]) // 8
            rng = random.Random(seed)
            prefix_st = []
            super_st = []
            for i in range(prefix_super_n):
                lo = (i * num_super) // prefix_super_n
                hi = ((i + 1) * num_super) // prefix_super_n
                pick = rng.randrange(lo, hi)
                prefix_st.append(pick)
                for j in range(lo, hi):
                    if j != pick:
                        super_st.append(j)
            prefix_256 = [st * 8 + off for st in prefix_st for off in range(8)]
            n_pre = len(prefix_256)
            w0_n = self.wave_ranges[0][1]
            w0_tiles = []
            rem_256 = []
            for i in range(w0_n):
                lo = (i * n_pre) // w0_n
                hi = ((i + 1) * n_pre) // w0_n
                pick = rng.randrange(lo, hi)
                w0_tiles.append(prefix_256[pick])
                for j in range(lo, hi):
                    if j != pick:
                        rem_256.append(prefix_256[j])
            rng.shuffle(w0_tiles)
            rng.shuffle(rem_256)
            rng.shuffle(super_st)
            wave_lists = [w0_tiles]
            cur = 0
            for _, t in self.wave_ranges[1:st_from]:
                wave_lists.append(rem_256[cur : cur + t])
                cur += t
            st_cur = 0
            for _, t in self.wave_ranges[st_from:]:
                cnt_st = t // 8
                wave_lists.append(super_st[st_cur : st_cur + cnt_st])
                st_cur += cnt_st
            self.waves = [
                torch.tensor(wl, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
                for wl in wave_lists
            ]
            max_smem_tiles = (
                (max(t for _, t in self.wave_ranges[:st_from]) + 31) // 32
            ) * 32
            self.final_max_smem_tiles = (
                (max(t // 8 for _, t in self.wave_ranges[st_from:]) + 31) // 32
            ) * 32
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            perm = torch.randperm(nt, generator=gen, dtype=torch.int32).to(dev)
            self.waves = [
                perm[s : s + t].unsqueeze(0).contiguous().clone()
                for s, t in self.wave_ranges
            ]
            max_smem_tiles = ((max(t for _, t in self.wave_ranges) + 31) // 32) * 32
            self.final_max_smem_tiles = max_smem_tiles

        # L2-resident final-wave K2 chunking for >= 1M FP8 H64 sequences whose final wave
        # K working set (> 52 MB) evicts B200 L2 cache across persistent Q-block waves.
        # Sub-waves share the exact same threshold & self.buf via ratchet_resume_cursor=True
        # (zero extra K3 stages, +3 KiB tile tables, bit-identical candidate set).
        w3_chunks_n = int(os.environ.get("FLASHINFER_RATCHET_W3_L2_CHUNKS", "3") or "0")
        if (
            (not is_mxfp4)
            and (heads == 64)
            and len(self.waves) >= 2
            and w3_chunks_n >= 2
            and self.wave_ranges[-1][1] > 1600
        ):
            last_w = self.waves[-1]
            L = last_w.shape[1]
            c_n = min(w3_chunks_n, L)
            self.final_wave_chunks = [
                last_w[:, (i * L) // c_n : ((i + 1) * L) // c_n].contiguous().clone()
                for i in range(c_n)
            ]
            if self.final_tile_mult == 8:
                other_st = [
                    t // 8 for _, t in self.wave_ranges[self.supertile_from_wave : -1]
                ]
                max_st_c = max([ch.shape[1] for ch in self.final_wave_chunks] + other_st)
                self.final_max_smem_tiles = ((max_st_c + 31) // 32) * 32
        else:
            self.final_wave_chunks = [self.waves[-1]]

        fp8_splits = 2 if (not is_mxfp4 and heads == 32 and n >= 32 * top_k) else 1
        num_banks = 8 if (is_mxfp4 or fp8_splits == 2) else 4
        if bank_span <= 0:
            if is_mxfp4:
                bank_span = 1024
            elif num_banks == 8:
                bank_span = 2304 if top_k == 2048 else (1152 if top_k == 1024 else 1024)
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
        max_dense_w0_keys = 4096 if top_k == 512 else 8192
        self.use_w0_dense = (
            os.environ.get("FLASHINFER_RATCHET_W0_DENSE", "1") == "1"
            and not (self.use_jump and self.jump_wave_idx == 0)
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

        w0_logits = self.w0_dense if self.use_w0_dense else self.dummy_dense
        k2_w0_args = (*gemm_base, w0_logits, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf_0, self.waves[0], m, n)
        k2_w0_fn = _compile_mxfp4_ratchet_k2(0, False, max_smem_tiles, cols0, prepare_sf, sms, _sig(k2_w0_args[:-2]), use_relu_trick=use_relu_trick, pdl=self.pdl, w0_dense=self.use_w0_dense)
        k2_filt_fn = _compile_mxfp4_ratchet_k2(64, True, max_smem_tiles, cols_filt, prepare_sf, sms, _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])), use_relu_trick=use_relu_trick, pdl=self.pdl)

        seed_fast = os.environ.get("FLASHINFER_RATCHET_SEED_FAST", "1") != "0"
        seed_cache12 = os.environ.get("FLASHINFER_RATCHET_SEED_CACHE12", "1") != "0"
        seed_mb = int(os.environ.get("FLASHINFER_RATCHET_SEED_MIN_BLOCKS", "0") or "0")
        w0_jump = 0 in self.jump_cfgs
        w0_j_rcfg, w0_j_ccfg = self.jump_cfgs.get(0, (0, 0))
        if self.use_w0_dense:
            w0k3_fast = os.environ.get("FLASHINFER_RATCHET_W0K3_FAST", "1") != "0"
            w0k3_mb = int(os.environ.get("FLASHINFER_RATCHET_W0K3_MIN_BLOCKS", "0") or "0")
            k3_w0_fn = compile_ratchet_dense_w0_selector(
                512,
                8,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                fast_w0k3=w0k3_fast,
                min_blocks_override=w0k3_mb,
                enable_jump=w0_jump,
                jump_cert_mode=self.w0_jump_cert,
            )
            k3_w0_fb_fn = compile_ratchet_dense_w0_fallback(
                512, 8, 4, pdl=self.pdl, deterministic=self.deterministic
            )
            k3_w0_fb_args = (self.w0_dense, self.waves[0], self.starts, self.ends, self.buf, self.thresholds, self.samples, self.dummy_queue, self.counts_a)
            k3_w0_args = (*k3_w0_fb_args, cutlass.Int32(w0_j_rcfg), cutlass.Int32(w0_j_ccfg))
        else:
            k3_w0_fn = compile_ratchet_seed_selector(
                512,
                8,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=False,
                enable_jump=w0_jump,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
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
            )
        k3_merge_fn = compile_ratchet_seed_selector(
            512,
            8,
            4,
            pdl=self.pdl,
            deterministic=self.deterministic,
            has_prior_bounds=True,
            enable_jump=False,
            prev_wave_jumped=False,
            seed_fast=seed_fast,
            cache12=seed_cache12,
            min_blocks_override=seed_mb,
        )
        need_merge_prev = any(
            (wi not in self.jump_cfgs) and ((wi - 1) in self.jump_cfgs)
            for wi in range(1, len(self.waves) - 1)
        )
        k3_merge_prev_fn = (
            compile_ratchet_seed_selector(
                512,
                8,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=False,
                prev_wave_jumped=True,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
            )
            if need_merge_prev
            else k3_merge_fn
        )
        k3_jump_fn = (
            compile_ratchet_seed_selector(
                512,
                8,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=True,
                prev_wave_jumped=False,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
            )
            if (self.use_jump and self.jump_wave_idx > 0)
            else k3_merge_fn
        )
        k3_jump_prev_fn = (
            compile_ratchet_seed_selector(
                512,
                8,
                4,
                pdl=self.pdl,
                deterministic=self.deterministic,
                has_prior_bounds=True,
                enable_jump=True,
                prev_wave_jumped=True,
                seed_fast=seed_fast,
                cache12=seed_cache12,
                min_blocks_override=seed_mb,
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
                8,
                cutlass.Float32,
                False,
                self.pdl,
                False,
                sort=self.sort,
            )
        else:
            sel_sig = tuple((t.dtype, t.ndim) for t in sel_args)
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
        k4_tensors = (*k4_gemm_base, self.k4_dense, self.starts, self.ends, self._thresh_storage, final_counts, self.k4_candidates, self.output, self.recovery_counters, self.recovery_queue, self.samples)
        tuning = tuple(sorted(dict(max_w_in_reg=32, num_epi_subtiles=1, math_registers=208, store_registers=88).items()))
        k4_fn = compile_recovery_k4(
            "mxfp4", "recover", 512, cols_filt, False, cutlass.Float32,
            min(sms // 8, self.recovery_rows // 4) * 8, 8, 512,
            _sig(k4_tensors, dynamic=(5, 10)), use_relu_trick, tuning,
            heads=32, glm_mid_idle=False, glm_short_recovery=(n < 32 * 512), pdl=self.pdl,
            native_bf16=False, native_fp16=False, deterministic=self.deterministic, sort=self.sort,
        )

        self.stages = [
            ("setup", KernelLaunch(setup_fn, testing.JitArguments(*setup_args), self.thresholds)),
            ("W0_K2", KernelLaunch(k2_w0_fn, testing.JitArguments(*k2_w0_args), self.buf_0)),
            ("W0_K3", KernelLaunch(k3_w0_fn, testing.JitArguments(*k3_w0_args), self.buf)),
        ]
        if k3_w0_fb_fn is not None:
            self.stages.append(
                ("W0_K3_fb", KernelLaunch(k3_w0_fb_fn, testing.JitArguments(*k3_w0_fb_args), self.buf))
            )
        cc, nc = self.counts_a, self.counts_b
        for wi in range(1, len(self.waves)):
            wt = self.waves[wi]
            self.stages.append((
                f"W{wi}_K2",
                KernelLaunch(k2_filt_fn, testing.JitArguments(*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, cc, self.buf, wt, m, n), self.buf),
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
        )
        k2_filt_fn = _compile_fp8_ratchet_k2(
            heads, top_k, init_c, True, max_smem_tiles, cols_filt, sms,
            _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[0])),
            use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
            flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
            tile_mult=1,
        )
        k2_final_fn = (
            _compile_fp8_ratchet_k2(
                heads, top_k, init_c, True, self.final_max_smem_tiles, cols_filt, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])),
                use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
                flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
                tile_mult=8,
            )
            if self.final_tile_mult == 8
            else k2_filt_fn
        )
        k2_final_resume_fn = (
            _compile_fp8_ratchet_k2(
                heads, top_k, init_c, True,
                self.final_max_smem_tiles if self.final_tile_mult == 8 else max_smem_tiles,
                cols_filt, sms,
                _sig((*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, self.counts_0, self.buf, self.waves[-1])),
                use_relu_trick=use_relu_trick, pdl=self.pdl, pair_queries=pair_queries,
                flash_epi=flash_epi, splits=splits, offsets32=use_offsets32_filt,
                tile_mult=self.final_tile_mult,
                resume_cursor=True,
            )
            if len(self.final_wave_chunks) > 1
            else None
        )

        seed_fast = os.environ.get("FLASHINFER_RATCHET_SEED_FAST", "1") != "0"
        seed_cache12 = os.environ.get("FLASHINFER_RATCHET_SEED_CACHE12", "1") != "0"
        seed_mb = int(os.environ.get("FLASHINFER_RATCHET_SEED_MIN_BLOCKS", "0") or "0")
        w0_jump = 0 in self.jump_cfgs
        w0_j_rcfg, w0_j_ccfg = self.jump_cfgs.get(0, (0, 0))
        if self.use_w0_dense:
            w0k3_fast = os.environ.get("FLASHINFER_RATCHET_W0K3_FAST", "1") != "0"
            w0k3_mb = int(os.environ.get("FLASHINFER_RATCHET_W0K3_MIN_BLOCKS", "0") or "0")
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
            )
            k3_w0_fb_fn = compile_ratchet_dense_w0_fallback(
                top_k, num_banks, qtile, pdl=self.pdl, deterministic=self.deterministic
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
                min_blocks_override=seed_mb,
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
            min_blocks_override=seed_mb,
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
                min_blocks_override=seed_mb,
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
                min_blocks_override=seed_mb,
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
                min_blocks_override=seed_mb,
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

        self.stages = [
            ("setup", KernelLaunch(setup_fn, testing.JitArguments(*setup_args), self.thresholds)),
            ("W0_K2", KernelLaunch(k2_w0_fn, testing.JitArguments(*k2_w0_args), self.buf_0)),
            ("W0_K3", KernelLaunch(k3_w0_fn, testing.JitArguments(*k3_w0_args), self.buf)),
        ]
        if k3_w0_fb_fn is not None:
            self.stages.append(
                ("W0_K3_fb", KernelLaunch(k3_w0_fb_fn, testing.JitArguments(*k3_w0_fb_args), self.buf))
            )
        cc, nc = self.counts_a, self.counts_b
        for wi in range(1, len(self.waves)):
            wt = self.waves[wi]
            use_st_k2 = wi >= self.supertile_from_wave
            is_last = wi == len(self.waves) - 1
            if is_last and len(self.final_wave_chunks) > 1:
                for ci, ch in enumerate(self.final_wave_chunks):
                    sfx = chr(ord("a") + ci)
                    k2_ch_fn = (k2_final_fn if use_st_k2 else k2_filt_fn) if ci == 0 else k2_final_resume_fn
                    self.stages.append((
                        f"W{wi}{sfx}_K2",
                        KernelLaunch(k2_ch_fn, testing.JitArguments(*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, cc, self.buf, ch, m, n), self.buf),
                    ))
            else:
                self.stages.append((
                    f"W{wi}_K2",
                    KernelLaunch(k2_final_fn if use_st_k2 else k2_filt_fn, testing.JitArguments(*gemm_base, self.dummy_dense, self.starts, self.ends, self._thresh_storage, cc, self.buf, wt, m, n), self.buf),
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
        for _, stage in self.stages:
            stage.run(candidate_k_block_ids)
        return self.output
