"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import torch

from flashinfer.utils import next_positive_power_of_2

_SM100_MMA_TILER_MN_CANDIDATES = [
    (128, 8),
    (128, 16),
    (128, 32),
    (128, 64),
    (256, 64),
    (128, 128),
    (256, 128),
    (128, 192),
    (256, 192),
    (128, 256),
    (256, 256),
]

# Tactic cache: (n, real_k, sm_count, sf_vec_size) -> dict[m_bucket -> tactic_tuple]
# Bounded by the number of unique (N, K) pairs in the model (typically < 50).
_SM100_MM_FP4_TACTIC_CACHE: dict[tuple, dict] = {}

# M bucket boundaries — powers of 2 for fast bucketing via
# next_positive_power_of_2 (imported from flashinfer.utils). Precompute through
# the largest profiled prefill shape so those decisions stay off the inference
# hot path, then clamp larger shapes to the final bucket.
_M_BUCKETS = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
)

# The matched SM100/SM107 microbenchmarks show that the old narrow-M
# orientation rule is no longer predictive above M=8192. Large-M preference
# also varies with N and cache state, so leave both orientations unpenalized
# there instead of imposing a new swap_ab=True rule.
_MM_FP4_SWAP_PENALTY_MAX_M = 8192


_CLUSTER_SHAPE_MN_CANDIDATES = [
    (1, 1),
    (1, 2),
    (1, 4),
    (2, 1),
    (2, 2),
    (2, 4),
    (4, 1),
    (4, 2),
    (4, 4),
]


def _compute_tactic_for_m(rep_m, n, real_k, sm_count, sf_vec_size):
    """Compute the best tactic for a specific (M, N, K) on a GPU with sm_count SMs.

    Used for mm_fp4(backend='cute-dsl') without autotune by taking the
    argmax of _score_block_scaled_tactic over kernel-feasible
    (tile, cluster, swap_ab), with prefetch disabled.
    """
    import cutlass

    from .dense_blockscaled_gemm_sm100 import Sm100BlockScaledPersistentDenseGemmKernel

    sf_dtype = cutlass.Float8E4M3FN if sf_vec_size == 16 else cutlass.Float8E8M0FNU

    def is_feasible(tile, cluster, swap_ab):
        kernel_m, kernel_n = (n, rep_m) if swap_ab else (rep_m, n)
        return Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
            cutlass.Float4E2M1FN,
            sf_dtype,
            sf_vec_size,
            cutlass.BFloat16,  # Note: BF16 or FP16 does not impact can_implement outcome
            tile,
            cluster,
            kernel_m,
            kernel_n,
            real_k,
            1,
            "k",
            "k",
            "m" if swap_ab else "n",
        )

    n_aligned = n % 8 == 0
    best_tactic = None
    best_score = -1.0
    for tile in _SM100_MMA_TILER_MN_CANDIDATES:
        for cluster in _CLUSTER_SHAPE_MN_CANDIDATES:
            if tile[0] == 256 and cluster[0] < 2:
                continue  # 2-CTA MMA (tile_m == 256) requires cluster_m >= 2
            # swap_ab is only valid for 8-aligned n
            for swap_ab in (False,) if not n_aligned else (False, True):
                score = _score_block_scaled_tactic(
                    rep_m, n, real_k, sm_count, tile, cluster, swap_ab
                )
                if score > best_score and is_feasible(tile, cluster, swap_ab):
                    best_score = score
                    best_tactic = (tile, cluster, swap_ab, False, "sm100", None)
    return best_tactic


def _score_block_scaled_tactic(
    m,
    n,
    real_k,
    sm_count,
    mma_tiler_mn,
    cluster_shape_mn,
    swap_ab,
    mma_inst_shape_m=None,
    batch=1,
):
    """Score a block-scaled cute-dsl GEMM tactic (higher means better).

    Reads only the problem shape, tile, cluster and swap_ab, not the data type. Its
    constants were calibrated on mm_fp4; it also picks the untuned SM107 mm_mxfp8
    tactic. Used for ranking candidates for both top-1 and autotune scenarios.

    mma_inst_shape_m defaults to the tile M. SM107 mm_mxfp8 passes half the tile M
    for B-reuse, where each CTA issues two MMA instructions and so computes 256 rows.

    batch counts independent (m, n) problems (bmm), each padded to whole tiles and clusters.
    """
    if m == 0 or n == 0:
        return 0.0
    tile_m, tile_n = mma_tiler_mn
    cga_m, cga_n = cluster_shape_mn
    prob_m = n if swap_ab else m
    prob_n = m if swap_ab else n

    # 1. Check tile-quantization efficiency from padding waste
    m_tiles = (prob_m + tile_m - 1) // tile_m
    n_tiles = (prob_n + tile_n - 1) // tile_n
    m_eff = prob_m / (m_tiles * tile_m)
    n_eff = prob_n / (n_tiles * tile_n)

    # A 256-row MMA instruction runs as 2-CTA cooperative MMA
    inst_m = tile_m if mma_inst_shape_m is None else mma_inst_shape_m
    cta_group = 2 if inst_m == 256 else 1
    rows_per_cta = tile_m // cta_group
    ctas_m = m_tiles * cta_group
    # 2. Wave quantization effects: count waves over the real CTA grid
    padded_ctas = (
        batch
        * ((ctas_m + cga_m - 1) // cga_m * cga_m)
        * ((n_tiles + cga_n - 1) // cga_n * cga_n)
    )
    num_waves = (padded_ctas + sm_count - 1) // sm_count

    # 3. Calculate per-CTA throughput: per-CTA tile is (rows_per_cta, tile_n).
    # Wide tiles are penalized at small K where the
    # K-pipeline cannot hide their latency.
    throughput = (tile_n / 256) ** 0.5
    if tile_n > 128:
        if real_k <= 1024:
            throughput *= 0.50
        elif real_k <= 2048:
            throughput *= 0.80

    score = m_eff * n_eff * throughput / (num_waves * tile_n * rows_per_cta // 128)

    # 4. Tie-breaking
    if cta_group == 2:
        # 2-CTA MMA: higher per-SM throughput at equal per-CTA tile
        score *= 1.05
    if prob_m > tile_m:
        # Cluster multicast hurts when the m-grid is thicker than one tile
        # cga_x.bit_length() for cga_x = 1/2/4 -> exponent 0/1/2
        score *= 0.95 ** (cga_n.bit_length() - 1)
        score *= 0.99 ** (cga_m.bit_length() - 1)

    # 5. Demote narrow tiles that cannot cover prob_n,
    # keeping the ranking total over all valid tactics.
    if tile_n < 64 and prob_n > tile_n:
        score *= 1e-6

    # 6. Penalize deviations from the established narrow-M orientation rule
    # mildly. At large M, N-dependent launch geometry and cache state can flip
    # the preferred orientation, so neither orientation receives a score
    # offset.
    rule_swap = (n % 8 == 0) and (1 <= m <= 32) and n > m
    if m <= _MM_FP4_SWAP_PENALTY_MAX_M and swap_ab != rule_swap:
        score *= 0.95
    return score


def _rank_mm_fp4_autotune_tactics(valid_tactics, m, n, real_k, sm_count, max_tactics):
    """Rank and return at most ``max_tactics`` actual mm_fp4 tactics.

    SM100 has two tactics per structural configuration because
    ``use_prefetch`` is a Boolean. SM103 and SM107 encode their architecture
    knobs in the final tuple field and usually have one tactic per grouping
    key. Counting actual tactics avoids assuming every ranked group expands
    to two benchmark candidates.
    """

    def score(tactic):
        tile, cluster, swap_ab, _, _, _ = tactic
        return _score_block_scaled_tactic(
            m, n, real_k, sm_count, tile, cluster, swap_ab
        )

    return sorted(valid_tactics, key=score, reverse=True)[:max_tactics]


# Per-tile cost of one persistent-kernel wave on SM100/SM103 MXFP8:
# K * ns_per_k + fixed_us, least-squares fit over every tactic of a cold-L2
# CUPTI sweep on B300. Only the ratios between tiles matter.
# Bump when _rank_mm_mxfp8_autotune_tactics orders differently: it is part of
# the tactic cache key, so cached shortlist winners retune once.
_MM_MXFP8_RANK_POLICY = "wave-fit-v1"

_MM_MXFP8_TILE_WAVE_COST = {
    # (tile_m, tile_n): (ns per K element, fixed us)
    (128, 8): (0.941, 2.36),
    (128, 16): (0.921, 2.87),
    (128, 32): (1.052, 2.78),
    (128, 64): (1.306, 0.62),
    (128, 128): (1.798, 1.15),
    (128, 192): (2.295, 1.59),
    (128, 256): (2.911, 2.30),
    (256, 64): (1.179, 0.64),
    (256, 128): (1.577, 1.09),
    (256, 192): (2.079, 1.47),
    (256, 256): (2.639, 2.12),
}
# Cluster shapes tried per (tile, swap_ab), most often fastest first.
_MM_MXFP8_CLUSTER_ORDER = {128: ((1, 1), (1, 2)), 256: ((2, 1), (2, 2))}
# Up to this M the swap-AB narrow tiles (kernel N = M) are listed first.
_MM_MXFP8_NARROW_MAX_M = 32
_MM_MXFP8_NARROW_TILES = 3
_MM_MXFP8_PREFETCH_MIN_K = 8192


def _mm_mxfp8_wave_count(m, n, sm_count, tile, cluster, swap_ab):
    tile_m, tile_n = tile
    prob_m, prob_n = (n, m) if swap_ab else (m, n)
    ctas_m = -(-prob_m // tile_m) * (2 if tile_m == 256 else 1)
    ctas_n = -(-prob_n // tile_n)
    ctas = (
        -(-ctas_m // cluster[0]) * cluster[0] * (-(-ctas_n // cluster[1]) * cluster[1])
    )
    return -(-ctas // sm_count)


def _rank_mm_mxfp8_autotune_tactics(valid_tactics, m, n, real_k, sm_count, max_tactics):
    """Return at most ``max_tactics`` of ``valid_tactics`` worth profiling.

    0 keeps the full search. Every split-K tactic is kept. Persistent tactics
    are grouped by (tile, swap_ab) and the groups ranked by the modeled time
    waves * (K * ns_per_k + fixed) from ``_MM_MXFP8_TILE_WAVE_COST``; each group
    contributes its preferred cluster shapes, plus the prefetch variants at long
    K. Up to M = 32 the narrowest swap-AB tiles covering M come first.
    """
    if max_tactics == 0 or len(valid_tactics) <= max_tactics:
        return valid_tactics
    split_k = [t for t in valid_tactics if t[-1] > 1]
    persistent = {t for t in valid_tactics if t[-1] == 1}
    if max_tactics < len(split_k) + 1:
        raise ValueError(
            "MXFP8 tactic budget must retain split-K and at least one persistent tactic"
        )
    prefetch = (False, True) if real_k >= _MM_MXFP8_PREFETCH_MIN_K else (False,)

    def group_cost(group):
        tile, swap_ab = group
        if tile not in _MM_MXFP8_TILE_WAVE_COST:
            return float("inf")
        ns_per_k, fixed_us = _MM_MXFP8_TILE_WAVE_COST[tile]
        waves = _mm_mxfp8_wave_count(
            m, n, sm_count, tile, _MM_MXFP8_CLUSTER_ORDER[tile[0]][0], swap_ab
        )
        return waves * (real_k * ns_per_k * 1e-3 + fixed_us)

    groups = sorted({(t[0], t[2]) for t in persistent}, key=group_cost)
    if m <= _MM_MXFP8_NARROW_MAX_M:
        narrow = sorted(
            {
                tile
                for tile, swap_ab in groups
                if swap_ab and tile[0] == 128 and tile[1] <= 64
            },
            key=lambda tile: (tile[1] < min(m, 64), tile[1]),
        )[:_MM_MXFP8_NARROW_TILES]
        groups = [(tile, True) for tile in narrow] + [
            g for g in groups if g not in {(tile, True) for tile in narrow}
        ]
    shortlist = list(split_k)
    for tile, swap_ab in groups:
        for cluster in _MM_MXFP8_CLUSTER_ORDER.get(tile[0], ()):
            for use_prefetch in prefetch:
                tactic = (tile, cluster, swap_ab, use_prefetch, 1)
                if tactic in persistent and tactic not in shortlist:
                    shortlist.append(tactic)
    # Tactics outside the modeled groups (other clusters) only fill a budget
    # the groups leave unused.
    shortlist += [t for t in valid_tactics if t[-1] == 1 and t not in shortlist]
    return shortlist[:max_tactics]


def _select_sm100_mm_fp4_cute_dsl_tactic(m, n, real_k, sm_count, sf_vec_size):
    """Select the best tactic for mm_fp4(backend='cute-dsl').

    On the first call for a given (N, K), precomputes the optimal tactic
    for each M bucket. Subsequent calls with any M just look up the bucket
    — runs in ~0.2 usec.

    Args:
        m: M dimension of the GEMM problem.
        n: N dimension of the GEMM problem.
        real_k: K dimension (unpacked, i.e. 2x the packed FP4 dimension).
        sm_count: Number of SMs on the target GPU.
        sf_vec_size: Scale-factor vector size (16 for nvfp4, 32 for mxfp4).

    Returns:
        Tactic tuple: (mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch,
                        kernel_type, use_tma_store)
    """
    cache_key = (n, real_k, sm_count, sf_vec_size)
    bucket_tactics = _SM100_MM_FP4_TACTIC_CACHE.get(cache_key)
    if bucket_tactics is None:
        bucket_tactics = {}
        for rep_m in _M_BUCKETS:
            bucket_tactics[rep_m] = _compute_tactic_for_m(
                rep_m, n, real_k, sm_count, sf_vec_size
            )
        _SM100_MM_FP4_TACTIC_CACHE[cache_key] = bucket_tactics

    bucket = min(next_positive_power_of_2(m), _M_BUCKETS[-1])
    return bucket_tactics[bucket]


# --- sm107 (Rubin) ----------------------------------------------------------
#
# sm107 does not replace the sm100 candidate set, it extends it. The sm100
# kernel runs on Rubin (sm_100f family target) and gemm_base.get_valid_tactics
# enumerates sm100 tactics alongside sm107 ones there, so both are reachable.
# The autotuner picks from both: over 110 tuned fp4_gemm shapes on DeepSeek-R1
# nvfp4 tp4 (Vera Rubin NVL72) its winners split sm100 29 / sm107 1 at M<=32,
# sm100 16 / sm107 4 at M 33-512, and sm107 41 / sm100 19 above that --
# narrow sm100 tiles win decode, wide sm107 tiles win prefill.
#
# So this scores the union with the same _score_block_scaled_tactic used for
# sm100 and for the top-N ranking, and emits whichever kernel won.
_SM107_MMA_TILER_MN_CANDIDATES = [
    (128, 64),
    (256, 64),
    (128, 128),
    (256, 128),
    (128, 192),
    (256, 192),
    (128, 256),
    (256, 256),
]

# (n, real_k, sm_count, sf_vec_size) -> dict[m_bucket -> tactic_tuple]
_SM107_MM_FP4_TACTIC_CACHE: dict[tuple, dict] = {}

# (n, real_k, sm_count) -> dict[m_bucket -> tactic_tuple | None]
_SM107_MM_MXFP8_TACTIC_CACHE: dict[tuple, dict] = {}

# SM107 MXFP8 block-scaled MMA: instruction K 64, K tile 128.
_SM107_MXFP8_MMA_INST_SHAPE_K = 64
_SM107_MXFP8_MMA_TILER_K = 128

# mm_mxfp8 also offers 512-row tiles: two 256-row MMAs per CTA (B-reuse).
_SM107_MXFP8_MMA_TILER_MN_CANDIDATES = _SM107_MMA_TILER_MN_CANDIDATES + [
    (512, 64),
    (512, 128),
    (512, 192),
    (512, 256),
]

# Untuned score weight for B-reuse, which loads each B tile once for both MMAs. On Rubin
# sweeps of MiniMax-M3 and Qwen linears (M buckets 1024-16384), weights 1.225-1.325
# pick the same tactics. B-reuse did not pay off at K <= 2048, so it is skipped there.
_SM107_MXFP8_B_REUSE_WEIGHT = 1.25

# Fixed for FP4, matching the tactic enumeration in gemm_base.py.
_SM107_MMA_INST_SHAPE_K = 128
_SM107_MMA_TILER_K = 256

# Kernel default since 60a54049f ("Default prefetch off for Rubin dense GEMM"):
# TRT-LLM's auto depth (num_ab_stage, 6-11 tiles) costs 25-40% untuned at
# generic shapes on Rubin.
_SM107_UNTUNED_PREFETCH_DIST = 0


def _compute_sm107_tactic_for_m(rep_m, n, real_k, sm_count, sf_vec_size):
    """Best mm_fp4 tactic for one (M, N, K) on sm107.

    Same structure as _compute_tactic_for_m, over the union of the sm100 and
    sm107 candidate sets, ranked by the same scorer.
    """
    import cutlass

    from .dense_blockscaled_gemm_sm100 import Sm100BlockScaledPersistentDenseGemmKernel

    try:
        from .dense_blockscaled_gemm_sm107 import (
            Sm107BlockScaledPersistentDenseGemmKernel,
        )
    except ImportError:
        Sm107BlockScaledPersistentDenseGemmKernel = None

    sf_dtype = cutlass.Float8E4M3FN if sf_vec_size == 16 else cutlass.Float8E8M0FNU
    n_aligned = n % 8 == 0

    def sm100_feasible(tile, cluster, swap_ab):
        kernel_m, kernel_n = (n, rep_m) if swap_ab else (rep_m, n)
        return Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
            cutlass.Float4E2M1FN,
            sf_dtype,
            sf_vec_size,
            cutlass.BFloat16,
            tile,
            cluster,
            kernel_m,
            kernel_n,
            real_k,
            1,
            "k",
            "k",
            "m" if swap_ab else "n",
        )

    def sm107_feasible(tile, inst_shape, cluster, swap_ab):
        kernel_m, kernel_n = (n, rep_m) if swap_ab else (rep_m, n)
        return Sm107BlockScaledPersistentDenseGemmKernel.can_implement(
            cutlass.Float4E2M1FN,
            sf_dtype,
            sf_vec_size,
            cutlass.BFloat16,
            tile,
            inst_shape,
            cluster,
            kernel_m,
            kernel_n,
            real_k,
            1,
            "k",
            "k",
            "m" if swap_ab else "n",
        )

    best_tactic = None
    best_score = -1.0

    # sm107 candidates are scored FIRST so that ties resolve to the
    # Rubin-native kernel. _score_block_scaled_tactic reads only tile, cluster
    # and swap_ab, so a tile offered by both kernels scores identically and the
    # strict `>` below keeps whichever was seen first. The autotuner's measured
    # preference is sm107 at large M (41/60 winners above M=512), so sm107 wins
    # ties; sm100's narrow tiles still win at decode because they score strictly
    # higher there.
    # sm107 candidates -- wider tiles on the Rubin-native kernel.
    #
    # mma_inst_shape_m is legal iff tiler_m == inst_m or tiler_m == 2 * inst_m
    # ("b_reuse"). Pinned to tiler_m (the equal case) so it agrees with the
    # scorer, which already treats tile_m == 256 as the 2-CTA cooperative MMA.
    #
    # swap_ab additionally requires m % 8 == 0 here: gemm_base gates the sm107
    # tactic path on m_aligned, so M=1 cannot swap on this kernel.
    if Sm107BlockScaledPersistentDenseGemmKernel is not None:
        m_aligned = rep_m % 8 == 0
        for tile in _SM107_MMA_TILER_MN_CANDIDATES:
            inst_shape = (tile[0], tile[1], _SM107_MMA_INST_SHAPE_K)
            for cluster in _CLUSTER_SHAPE_MN_CANDIDATES:
                if tile[0] == 256 and cluster[0] < 2:
                    continue
                swap_options = (False, True) if (n_aligned and m_aligned) else (False,)
                for swap_ab in swap_options:
                    if swap_ab and not n_aligned:
                        continue
                    score = _score_block_scaled_tactic(
                        rep_m, n, real_k, sm_count, tile, cluster, swap_ab
                    )
                    if score > best_score and sm107_feasible(
                        tile, inst_shape, cluster, swap_ab
                    ):
                        best_score = score
                        best_tactic = (
                            tile,
                            cluster,
                            swap_ab,
                            False,  # use_prefetch is sm100-only
                            "sm107",
                            (
                                inst_shape[0],
                                tile[1],
                                _SM107_MMA_INST_SHAPE_K,
                                _SM107_MMA_TILER_K,
                                _SM107_UNTUNED_PREFETCH_DIST,
                            ),
                        )

    # sm100 candidates -- the only ones that can express tile_n < 64, which is
    # what wins at decode M once swap_ab puts the small dimension on the N axis.
    for tile in _SM100_MMA_TILER_MN_CANDIDATES:
        for cluster in _CLUSTER_SHAPE_MN_CANDIDATES:
            if tile[0] == 256 and cluster[0] < 2:
                continue  # 2-CTA MMA (tile_m == 256) requires cluster_m >= 2
            for swap_ab in (False,) if not n_aligned else (False, True):
                score = _score_block_scaled_tactic(
                    rep_m, n, real_k, sm_count, tile, cluster, swap_ab
                )
                if score > best_score and sm100_feasible(tile, cluster, swap_ab):
                    best_score = score
                    best_tactic = (tile, cluster, swap_ab, False, "sm100", None)

    return best_tactic


def _select_sm107_mm_fp4_cute_dsl_tactic(m, n, real_k, sm_count, sf_vec_size):
    """Select the best mm_fp4(backend='cute-dsl') tactic on sm107.

    Mirrors _select_sm100_mm_fp4_cute_dsl_tactic: the per-M-bucket table is
    computed once per (N, K, sm_count, sf_vec_size) and then looked up.

    Returns a tactic tuple whose kernel_type is "sm100" or "sm107" depending on
    which candidate scored highest; both run on Rubin.
    """
    cache_key = (n, real_k, sm_count, sf_vec_size)
    bucket_tactics = _SM107_MM_FP4_TACTIC_CACHE.get(cache_key)
    if bucket_tactics is None:
        bucket_tactics = {}
        for rep_m in _M_BUCKETS:
            bucket_tactics[rep_m] = _compute_sm107_tactic_for_m(
                rep_m, n, real_k, sm_count, sf_vec_size
            )
        _SM107_MM_FP4_TACTIC_CACHE[cache_key] = bucket_tactics

    bucket = min(next_positive_power_of_2(m), _M_BUCKETS[-1])
    return bucket_tactics[bucket]


def _get_sm107_mxfp8_tactics(m, n, real_k, c_cutlass_dtype):
    """SM107-kernel tactics that can run an mm_mxfp8 (M, N, K); used by both the
    SM107 cute-dsl runner's autotune enumeration and the untuned selector.

    Each tactic is (mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m).
    """
    import cutlass

    from .dense_blockscaled_gemm_sm107 import (
        Sm107BlockScaledPersistentDenseGemmKernel,
    )

    tactics = []
    for tile in _SM107_MXFP8_MMA_TILER_MN_CANDIDATES:
        for mma_inst_shape_m in (128, 256):
            inst_shape = (mma_inst_shape_m, tile[1], _SM107_MXFP8_MMA_INST_SHAPE_K)
            for cluster in _CLUSTER_SHAPE_MN_CANDIDATES:
                for swap_ab in (False, True):
                    kernel_m, kernel_n = (n, m) if swap_ab else (m, n)
                    if Sm107BlockScaledPersistentDenseGemmKernel.can_implement(
                        cutlass.Float8E4M3FN,
                        cutlass.Float8E8M0FNU,
                        32,
                        c_cutlass_dtype,
                        tile,
                        inst_shape,
                        cluster,
                        kernel_m,
                        kernel_n,
                        real_k,
                        1,
                        "k",
                        "k",
                        "m" if swap_ab else "n",
                        mma_tiler_k=_SM107_MXFP8_MMA_TILER_K,
                    ):
                        tactics.append((tile, cluster, swap_ab, mma_inst_shape_m))
    return tactics


def _compute_sm107_mxfp8_tactic_for_m(rep_m, n, real_k, sm_count):
    """Best SM107-kernel mm_mxfp8 tactic for the M bucket topped by rep_m, or None if
    none fits.

    Ranked by _score_block_scaled_tactic at rep_m, with B-reuse tactics weighted by
    _SM107_MXFP8_B_REUSE_WEIGHT and skipped at K <= 2048. The pick serves every M in
    (rep_m / 2, rep_m], over which B-reuse's 512-row tiles change the wave count more
    than other tiles do, so a B-reuse pick must also outscore the best other tactic at
    5/8, 3/4 and 7/8 of rep_m.
    """
    import cutlass

    def score(m, tactic):
        tile, cluster, swap_ab, mma_inst_shape_m = tactic
        s = _score_block_scaled_tactic(
            m, n, real_k, sm_count, tile, cluster, swap_ab, mma_inst_shape_m
        )
        return s * _SM107_MXFP8_B_REUSE_WEIGHT if mma_inst_shape_m != tile[0] else s

    best = {}  # B-reuse or not -> (score at rep_m, tactic)
    for tactic in _get_sm107_mxfp8_tactics(rep_m, n, real_k, cutlass.BFloat16):
        tile, _, _, mma_inst_shape_m = tactic
        b_reuse = mma_inst_shape_m != tile[0]
        if b_reuse and real_k <= 2048:
            continue
        s = score(rep_m, tactic)
        if s > best.get(b_reuse, (-1.0, None))[0]:
            best[b_reuse] = (s, tactic)
    plain = best.get(False, (None, None))[1]
    b_reuse = best.get(True, (None, None))[1]
    if b_reuse is None:
        return plain
    if plain is None:
        return b_reuse
    for eighths in (8, 7, 6, 5):
        m = max(rep_m * eighths // 8, 1)
        if score(m, b_reuse) <= score(m, plain):
            return plain
    return b_reuse


def _select_sm107_mm_mxfp8_cute_dsl_tactic(m, n, real_k, sm_count):
    """Untuned mm_mxfp8(backend='cute-dsl') tactic on sm107, or None if the SM107
    kernel cannot run the shape.
    """
    cache_key = (n, real_k, sm_count)
    bucket_tactics = _SM107_MM_MXFP8_TACTIC_CACHE.get(cache_key)
    if bucket_tactics is None:
        bucket_tactics = {
            rep_m: _compute_sm107_mxfp8_tactic_for_m(rep_m, n, real_k, sm_count)
            for rep_m in _M_BUCKETS
        }
        _SM107_MM_MXFP8_TACTIC_CACHE[cache_key] = bucket_tactics

    bucket = min(next_positive_power_of_2(m), _M_BUCKETS[-1])
    return bucket_tactics[bucket]


# Bump when _rank_sm107_mxfp8_autotune_tactics or its portfolio changes: it is part
# of the SM107 runner's tactic cache key, so cached shortlist winners retune once.
_SM107_MXFP8_RANK_POLICY = "portfolio-v1"

# Upper M of each band of _SM107_MXFP8_PORTFOLIO; the last band is unbounded.
_SM107_MXFP8_PORTFOLIO_M_BANDS = (32, 256, 1024, 4096)

# Per M band, tactics (mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m)
# picked greedily from full-search sweeps over public dense shapes to cover the
# winners the untuned selector misses. Up to M = 32 the split-K runners win, so the
# SM107 kernel only offers the selector's pick there.
_SM107_MXFP8_PORTFOLIO = (
    (),
    (
        ((256, 64), (2, 1), True, 256),
        ((128, 64), (1, 1), True, 128),
        ((256, 64), (2, 4), False, 256),
        ((256, 128), (2, 1), True, 256),
        ((256, 192), (2, 4), False, 256),
        ((256, 128), (2, 2), False, 256),
        ((256, 128), (2, 4), False, 256),
        ((256, 64), (2, 1), False, 256),
        ((128, 64), (1, 1), False, 128),
        ((256, 256), (2, 2), False, 256),
        ((256, 192), (2, 2), False, 256),
    ),
    (
        ((256, 256), (2, 4), False, 256),
        ((256, 192), (2, 2), False, 256),
        ((512, 192), (2, 1), False, 256),
        ((256, 128), (2, 4), False, 256),
        ((256, 256), (2, 2), False, 256),
        ((512, 256), (2, 1), False, 256),
        ((256, 64), (2, 4), False, 256),
        ((256, 256), (1, 4), False, 128),
        ((512, 256), (4, 1), True, 256),
        ((256, 192), (2, 1), False, 256),
        ((256, 192), (1, 2), True, 128),
        ((256, 256), (2, 1), False, 256),
        ((512, 256), (4, 1), False, 256),
        ((128, 128), (1, 1), False, 128),
        ((256, 128), (2, 1), False, 256),
    ),
    (
        ((256, 256), (2, 4), False, 256),
        ((512, 256), (2, 4), False, 256),
        ((256, 256), (2, 2), False, 256),
        ((256, 192), (2, 1), False, 256),
        ((512, 192), (2, 1), False, 256),
        ((512, 256), (2, 2), False, 256),
        ((256, 128), (2, 2), False, 256),
        ((512, 128), (2, 4), False, 256),
        ((256, 256), (1, 4), False, 128),
        ((256, 192), (2, 2), False, 256),
        ((256, 256), (2, 1), False, 256),
        ((256, 192), (1, 2), False, 128),
        ((256, 128), (2, 4), False, 256),
        ((512, 192), (2, 4), False, 256),
        ((256, 256), (4, 1), False, 256),
    ),
    (
        ((256, 256), (2, 4), False, 256),
        ((256, 256), (1, 2), False, 128),
        ((512, 256), (2, 2), False, 256),
        ((512, 128), (2, 4), False, 256),
        ((256, 256), (2, 2), False, 256),
        ((512, 256), (2, 4), False, 256),
        ((256, 256), (2, 1), False, 256),
        ((256, 256), (1, 1), False, 128),
        ((512, 128), (2, 4), True, 256),
        ((512, 256), (2, 1), False, 256),
        ((256, 256), (4, 2), False, 256),
        ((256, 192), (2, 1), False, 256),
        ((256, 192), (2, 1), True, 256),
        ((256, 192), (1, 2), False, 128),
        ((512, 192), (2, 1), False, 256),
    ),
)


def _rank_sm107_mxfp8_autotune_tactics(
    valid_tactics, m, n, real_k, sm_count, max_tactics
):
    """Return at most ``max_tactics`` of the SM107 kernel's ``valid_tactics`` worth
    profiling: the untuned selector's pick, then the M band's portfolio entries that
    can run the shape, topped up from the selector's score to the band's size when
    some cannot. 0 keeps the full search.
    """
    if max_tactics == 0 or len(valid_tactics) <= max_tactics:
        return valid_tactics
    valid = set(valid_tactics)
    band = sum(m > upper for upper in _SM107_MXFP8_PORTFOLIO_M_BANDS)
    portfolio = _SM107_MXFP8_PORTFOLIO[band]
    target = min(max_tactics, 1 + len(portfolio))
    shortlist = []
    pick = _select_sm107_mm_mxfp8_cute_dsl_tactic(m, n, real_k, sm_count)
    if pick in valid:
        shortlist.append(pick)
    shortlist += [t for t in portfolio if t in valid and t not in shortlist]
    if len(shortlist) < target:

        def score(t):
            tile, cluster, swap_ab, inst_m = t
            s = _score_block_scaled_tactic(
                m, n, real_k, sm_count, tile, cluster, swap_ab, inst_m
            )
            return s * _SM107_MXFP8_B_REUSE_WEIGHT if inst_m != tile[0] else s

        rest = sorted((t for t in valid_tactics if t not in shortlist), key=score)
        shortlist += rest[::-1][: target - len(shortlist)]
    return shortlist[:target]


def validate_tf32_gemm_inputs(a, b, out=None) -> tuple[int, int, int]:
    """Check ``a[M, K]`` row-major, ``b[K, N]`` column-major and (if given)
    ``out[M, N]`` row-major FP32 tensors on one CUDA device; return ``(M, N, K)``."""
    tensors = (a, b) if out is None else (a, b, out)
    if any(not isinstance(t, torch.Tensor) for t in tensors):
        raise ValueError("a, b and out must be torch tensors")
    if any(t.ndim != 2 for t in tensors):
        raise ValueError("TF32 split-K GEMM accepts only 2D tensors")
    if a.device.type != "cuda" or any(t.device != a.device for t in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if any(t.dtype != torch.float32 for t in tensors):
        raise ValueError("a, b and out must be float32")
    if not a.is_contiguous() or not b.t().is_contiguous():
        raise ValueError("a must be row-major and b column-major")
    if out is not None and not out.is_contiguous():
        raise ValueError("out must be row-major")
    if any(t.data_ptr() % 16 for t in tensors):
        raise ValueError("a, b and out must be 16-byte aligned")
    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(
            f"incompatible shapes: a is {tuple(a.shape)}, b is {tuple(b.shape)}"
        )
    n = b.shape[1]
    if out is not None and out.shape != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    return m, n, k


def _check_sm12x_blockscaled_alignment(backend, a, b, a_descale, b_descale, out):
    # b12x declares 32B payloads in TVM-FFI and reads scales via raw 16B pointers.
    payload_align = 32 if backend == "b12x" else 16
    for name, tensor, align in (
        ("a", a, payload_align),
        ("b", b, payload_align),
        ("a_descale", a_descale, 16),
        ("b_descale", b_descale, 16),
        ("out", out, 16),
    ):
        if tensor is None:
            continue
        ptr = tensor.data_ptr()
        if not ptr:
            raise ValueError(f"{backend} requires nonempty {name}.")
        if ptr % align:
            raise ValueError(f"{backend} requires {align}-byte aligned {name}.")
