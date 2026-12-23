"""The schedule rules of sm_107a (Rubin: 212 SMs on two dies, each with its own memory; the same shared memory per SM
as SM100), measured there on the test set's shapes. ``CuteMoE`` applies them on top of ``schedule``'s (the SM100
rules) where the GPU is sm_107a; the kernels and their output bits are those of the other rules (only the fused
finalize's order of adds varies):

- short batches: the gate/up and down as weight pairs except by die (two 128-row weight blocks per tile sharing each
  activation load: ``weight_pair_gate_up``, ``weight_pair_down``; the unfused down's K tiles ``weight_pair_down_k``;
  at block_m <= 32 the gate/up's K tiles of 256, ``weight_pair_gate_up_k``), the down's stages at sm_107a's whole
  shared memory at block_m <= 32 and before its weight pairs from M = 2 (``short_down_smem``), the gate/up
  at block_m 16 without weight pairs 8 stages of K 256 (``gate_up_k256``; gated shapes by die keep K 512);
- long batches: MMAs of K 128 (``k128_mmas``), their own CTA-pair limits (``two_cta_gate_up``, by die fewer;
  ``down_pairs``), variable-N weight-major pairs (``Rules.w256``), the token-major down pairs over two N tiles
  (``wide_down_pairs``), the 1-CTA gate/up's weights without the 256 B L2 promotion (``gate_up_weight_l2_256``),
  the non-gated gate/up's worker-warp registers (``gate_up_worker_regs``), the gate/up -> down boundary with PDL where
  the down is 1-CTA, at H above 1024 (``long_pdl``);
- the unit direct GEMMs keep only the batches whose CTAs fit them well (``direct_unit``).

The GEMMs by die over weights split on the dies' memory follow ``schedule_die`` (sm_107a's and SM100 / SM103's).
"""

from . import schedule
from .schedule import cdiv, direct_down_stages, padded_rows

# the short batches' weight pairs (weight_pair_gate_up: N1 at least WPAIR_GU_N and M at least WPAIR_GU_M, or below
# WPAIR_GU_M at least WPAIR_GU_SM_TILES pair tiles per SM; weight_pair_down: I and M at least WPAIR_DN_I / WPAIR_DN_M)
WPAIR_GU_N = 2048
WPAIR_GU_M = 32
WPAIR_GU_SM_TILES = 8
WPAIR_DN_I = 1024
WPAIR_DN_M = 8
# from this H the weight pairs' gate/up takes K tiles of 256 at block_m <= 32 (weight_pair_gate_up_k) and the
# weight-pair down at block_m <= 32 the stages of sm_107a's 327 KB (short_down_smem)
WPAIR_K256_H = 2048
# the shared memory a CTA can use on sm_107a (327 KB; the device attributes report the 227 KB of SM100)
SM107_CTA_SMEM = 334848
# the long batches' 1-CTA down GEMMs with PDL after the gate/up (long_pdl): above this H
LONG_PDL_H = 1024
# the unit direct GEMMs' limit (direct_unit): gate/up CTAs per SM
DIRECT_GU_CTAS = 2.25
# from this H the long batches' 1-CTA gate/up loads its weights with the 128 B L2 promotion (gate_up_weight_l2_256)
GU_L2_128_H = 2048
# the short batches' gate/up at M <= GU_CLAIM_M claims its tiles at H >= GU_CLAIM_H (gate_up_claim)
GU_CLAIM_M = 4
GU_CLAIM_H = 4096
# the long batches' gate/up CTA pairs (two_cta_gate_up: an expert's gate/up weights of at least 8 MB to an expected
# padding ratio of GU_PAIR_PAD, at least 4 MB to GU_PAIR_PAD_SMALL) and down CTA pairs (down_pairs)
GU_PAIR_PAD = 1.35
GU_PAIR_PAD_SMALL = 1.05
# by die (schedule_die.die_schedule): the gate/up pairs only from GU_PAIR_DIE_RPE routes per expert
GU_PAIR_DIE_RPE = 144
DOWN_PAIR_PAD = 1.36
DOWN_PAIR_PAD_HIGH_RPE = 1.25
# down_pairs: the unfused down's tighter padding limit (DOWN_PAIR_PAD_HIGH_RPE) from this many routes per expert
DOWN_PAIR_HIGH_RPE = 288
# Rules.w256's low interval: up to one 16-row MMA step below 256 routes per expert
W256_LOW_RPE = 240


def two_cta_gate_up(m, topk, h, n1, experts, die=False):
    """Long batches on sm_107a (with the K-128 MMAs, ``k128_mmas``): whether the token-major gate/up runs as CTA pairs
    (``schedule.two_cta_gate_up`` elsewhere): where an expert's gate/up weights (h x n1 / 2 bytes) are at least 8 MB and the
    expected rows padded to 256 at most GU_PAIR_PAD times those padded to 128, or at least 4 MB and at most
    GU_PAIR_PAD_SMALL. The pairs load each weight row once per 256 tokens: with the K-128 MMAs they are faster
    the larger the weights and the less the padding (up to 16% at M = 4096-16384), and below these limits the padded
    rows cost more energy than the pairs save at the GPU's power limit (up to 5% slower). Measured on the test set's
    gated and ReLU2 shapes at M = 4096-16384 (19 cells).

    ``die`` (the gate/up by die over the split copy, ``schedule_die.die_schedule``): also at least GU_PAIR_DIE_RPE routes per
    expert. At about 128 (one 128-row block per expert, a pair tile half padding) the 1-CTA gate/up by die was 2-5%
    faster (DeepSeek-V3 and Muse-Spark at M = 4096, DeepSeek-V4.1-Flash at M = 8192; per-token and per-tensor, both
    finalize settings), the pairs 4-18% faster from 160 routes per expert on."""
    if die and m * topk < GU_PAIR_DIE_RPE * experts:
        return False
    wmb = h * n1 / 2 / 1e6
    ratio = padded_rows(m, topk, experts, 256) / padded_rows(m, topk, experts, 128)
    return (wmb >= 8 and ratio <= GU_PAIR_PAD) or (
        wmb >= 4 and ratio <= GU_PAIR_PAD_SMALL
    )


def down_pairs(m, topk, h, i, experts, fused):
    """Long batches on sm_107a: whether the down GEMM runs as token-major CTA pairs also where ``schedule.down_pairs`` does not:
    at I > 1024 where the expected rows paired are at most DOWN_PAIR_PAD times those padded to 128, fused, or
    unfused at H >= 4096, from 288 routes per expert (2.25 row blocks of 128) only to DOWN_PAIR_PAD_HIGH_RPE.
    The pairs load each weight row once per 256 tokens; with the K-128 MMAs the padded rows cost less than on SM100.
    Fused (against the 1-CTA token-major GEMM): 4-21% faster at ratios 1.20-1.35. Unfused (against the weight-major
    GEMM): 1.2-16% faster at H >= 4096 below 288 routes per expert; from about 300 routes at ratios 1.32-1.33 2-3.6%
    slower in short bursts (level to 2% faster at the power limit); at H <= 2048 (Nemotron 3 Ultra / Super) 4-6%
    slower. Measured to a ratio of 1.349 on the test set's shapes with I > 1024."""
    if i <= 1024 or not (fused or h >= 4096):
        return False
    limit = (
        DOWN_PAIR_PAD
        if fused or m * topk < DOWN_PAIR_HIGH_RPE * experts
        else DOWN_PAIR_PAD_HIGH_RPE
    )
    return padded_rows(m, topk, experts, 256) <= limit * padded_rows(
        m, topk, experts, 128
    )


def gate_up_weight_l2_256(h, two):
    """Whether the long batches' token-major gate/up loads its weights with the TMA's 256 B L2 promotion
    (``GroupedGemm(w_l2_256)``; SM100 / SM103 and by die: always): as CTA pairs, and at H < GU_L2_128_H. On the
    ordinary weights half of each tile's weights come through the other die, whose L2 also serves the promoted second
    halves. The 1-CTA gate/up with the 128 B promotion instead: 0.974-1.000x the time on the test set's shapes with
    H >= 2048 (M = 1024-16384, 17 cells per mode; per-token and per-tensor, both finalize settings; geometric mean
    0.984-0.988), 0.974-0.989x at H >= 4096 (DeepSeek-V3 / Muse-Spark / GLM-5.3-Flash at M = 2048, DeepSeek-V4.1-Flash /
    GLM-5.3-Flash / Qwen3.8 at M = 4096), and at the power limit 0.975-1.002x. At H = 1024 (Nemotron 3 Super) 0.988-1.000x
    except at M = 1024 with per-tensor input, 1.017-1.024x on two GPUs. As CTA pairs without it (with the down's
    token-major weights too) 1.3-1.8% slower in short bursts at M = 16384 and 1-1.4% at Nemotron 3 Ultra's M = 4096."""
    return two or h < GU_L2_128_H


def k128_mmas(long):
    """Whether a grouped GEMM takes MMAs of K 128 (``GroupedGemm(k128)``): the long batches' GEMMs on sm_107a (the
    token-major gate/up and down, their CTA pairs, the weight-major down). There the K-64 MMAs keep the tensor cores
    about twice as busy as K-128 MMAs for the same work; K 128 makes the long batches up to 7% faster at the GPU's
    power limit (with ``two_cta_gate_up_sm107``; without it two shapes were 1.5-2.4% slower at M = 16384). Same
    output bits as K 64. The short batches, bound by the weights' DRAM traffic, gain at most 0.5%."""
    return long


def weight_pair_gate_up(m, n1, sf_gather, experts, total_experts, topk, sms, die=False):
    """Short batches on sm_107a: whether the weight-major gate/up runs as weight pairs (``GroupedGemm(wpair)``: two
    128-row weight blocks per tile and stage, one activation box for both MMAs; the most stages that fit): at
    N1 >= WPAIR_GU_N (16 or more N tiles per expert) and M >= WPAIR_GU_M, except with the activation scales of
    ``sf_gather_mode`` 1. On sm_107a the short batches' GEMMs with one 128-row block per tile reach 67-71% of the DRAM
    bandwidth (FlashInfer's TRT-LLM and CuTe-DSL swap-AB kernels up to 73%): the pairs halve the activation loads and the
    per-tile costs, 3.2-6.3% faster end to end at M = 32-512 on the test set's seven larger shapes (with
    ``weight_pair_down``), 1-1.5% at block_m 64. At N1 < 2048 they are up to 12% slower, with mode 1 (Nemotron 3 Ultra at
    M = 1024) slower. Below M = 32 the pairs halve the tile count, which then decides: weight pairs where the expected
    pair tiles (``experts`` local experts of ``total_experts`` with at least one of the m x topk routes, uniform
    routing, times the N tile pairs) are at least WPAIR_GU_SM_TILES per SM: 1.3-2.6% faster at 8.6-24 per SM (Nemotron
    3 Ultra at M = 8, 16, Qwen3.8 and Nemotron 3 Super at M = 16, Muse-Spark at M = 8, 16); fewer tiles leave the last
    wave short (4.3 per SM: 3.9% slower). Not by die (``die``, ``schedule_die.die_schedule``), with ``weight_pair_down``: there
    the GEMMs read their own die's memory, and one 128-row block per tile is 0.976-1.007x the time of the pairs at
    M = 1-2048 on the test set's six shapes with experts of at least 4 MiB (the gate/up's part alone up to 1.8% slower
    on DeepSeek V3 at M = 32-512, 0.94-1.00x elsewhere), with both 0.92-1.01x (geometric mean 0.978-0.981 per mode;
    per-token and per-tensor, both finalize settings)."""
    if die or not (n1 >= WPAIR_GU_N and sf_gather != 1):
        return False
    if m >= WPAIR_GU_M:
        return True
    live = experts * (1 - (1 - 1 / total_experts) ** (m * topk))
    return live * cdiv(n1 // 128, 2) >= WPAIR_GU_SM_TILES * sms


def gate_up_k256(bm, die=False, gated=True):
    """Short batches on sm_107a: whether the weight-major gate/up at block_m 16 (without weight pairs,
    ``weight_pair_gate_up``, which take precedence) takes 8 stages of
    K 256 instead of 4 of K 512 (the same shared memory; the same output bits): the MMAs start on smaller stages
    while the weights stream. 1-3.8% faster on the test set's gated shapes at M = 2-128 (Qwen3.8-2.4T at M = 2
    0.6-1.8%), level on Nemotron 3 Super and Ultra. Not by die (``die``, ``schedule_die.die_schedule``) for gated shapes: there the
    gate/up keeps K 512 (7 stages of ``schedule_die.die_cta_smem``, ``die_gate_up_stages``, instead of 14 of K 256), as FlashInfer's
    TRT-LLM localized MoE picks at M = 8 (``128x8x512u2_s5``): 0.988-0.999x the time on the test set's five gated
    shapes above 4 MiB per expert at M = 2-512 (split and copy layouts; per-token and per-tensor input, both finalize
    settings; the same output bits), level at M = 2-4 on DeepSeek-V4.1-Flash and Muse-Spark; Nemotron 3 Ultra (ReLU2)
    1.002-1.004x at M = 8-128, hence gated only."""
    return bm == 16 and not (die and gated)


def long_pdl(h):
    """The long batches' gate/up -> down boundary with PDL (``CuteMoE._long_down_pdl``: the 1-CTA down GEMMs, launched
    with PDL after a gate/up that triggers at its start, ``GroupedGemm(trigger_early)``, and before its wait load the
    weights of their first stages): at H above LONG_PDL_H. At the long-batch M where the down is 1-CTA, per-token and
    per-tensor input, ordinary and split weights: fused 0.942-0.977x the time (Cohere North-Mini-Code 1.0),
    0.954-0.989x (Qwen3.6-35B), 0.989-1.000x on the larger shapes; unfused 0.957-0.960x, 0.974-0.994x and
    0.991-1.001x. At H = 1024 (Nemotron 3 Super, the one such shape measured) slower: unfused 2.6-3.7% at M = 3072,
    fused per-tensor about 1% at M = 1024-2048. The CTA-pair downs launched early as well (their pair index from the
    TPC) gained up to 2.2% more on the larger shapes, for about three times the code."""
    return h > LONG_PDL_H


def gate_up_worker_regs(long, gated):
    """The registers of the gate/up's worker warps (load, MMA, scale and gather warps; the epilogue warps get the rest
    of the register file, ``GroupedGemm(worker_regs)``): 48 for the long batches' token-major gate/up of non-gated
    shapes (ReLU2), else 32. At 32 the gather warps' tokens of a tile spill; at 48 they do not and the gate/up runs
    faster, but its CTAs drift further apart over the static tile order, so the experts' weights are shared less in
    L2 (2-12% more L2 misses: Muse-Spark, Qwen3.8-2.4T, Nemotron 3 Super at M = 16384). Non-gated: Nemotron 3 Super
    0.970-0.991x the time (at the power limit 0.976-0.981x) at M = 1024-16384, Nemotron 3 Ultra 0.976-0.995x (0.986-0.994x)
    at M = 2048-16384, their gate/up bound by its row gathers (Super: tensor pipes 23% busy). Gated shapes: mostly
    within 1% but slower where the DRAM bound (Muse-Spark at M = 16384 4.2%) or at the power limit (Qwen3.8-2.4T at
    M = 16384, GLM-5.3-Flash at M = 8192: 1.3-1.4%)."""
    return 48 if long and not gated else 32


def gate_up_claim(m, h):
    """Short batches on sm_107a over the ordinary weights: whether the weight-major gate/up claims its tiles
    (``GroupedGemm(claim_tiles=1)``: each CTA's tiles after its first two from a counter) also where
    ``schedule.claim_tiles`` leaves it round-robin: at M <= GU_CLAIM_M and H >= GU_CLAIM_H, i.e. tiles of at least
    256 KB of weights. Round-robin leaves the CTAs with one more tile than the others a full tile's time behind when
    the last wave is short (Qwen3.8-2.4T at M = 2: 640 tiles on 212 SMs, 0.965-0.968x the time with the claims); level
    (0.990-1.007x) on the test set's other gated shapes with H >= 4096 at M = 1-4. At H <= 2048 the claims' atomics
    cost more than the short tiles' tail (Nemotron 3 Super at M = 1 and 4 1.015-1.019x)."""
    return m <= GU_CLAIM_M and h >= GU_CLAIM_H


def weight_pair_down(m, i, die=False):
    """Short batches on sm_107a: whether the weight-major down GEMM runs as weight pairs (``GroupedGemm(wpair)``, K
    tiles of 128, the most stages that fit, two accumulators): at I >= WPAIR_DN_I and M >= WPAIR_DN_M, fused or not.
    Below (M <= 4 on the grouped path, I < 1024) up to 5% slower unfused and 2-14% slower fused. Not by die (``die``):
    one 128-row block per tile is 0.95-1.01x the time there (``weight_pair_gate_up``)."""
    return not die and i >= WPAIR_DN_I and m >= WPAIR_DN_M


def weight_pair_down_k(bm, i, fused):
    """K tile of the weight-pair down GEMM (``weight_pair_down``): 512 for the unfused down GEMM at block_m 64 where 512
    divides I, else 128 (the most stages). At block_m 64 the K-512 tiles are 1.5-2% faster where they apply in the test
    set (Qwen3.8 at M = 2048, DeepSeek V3 at M = 1536) and level elsewhere; K 128 is up to 1% faster below block_m 64
    and with the fused finalize."""
    return 512 if bm == 64 and i % 512 == 0 and not fused else 128


def weight_pair_gate_up_k(h, bm, bk):
    """K tile of the weight-pair gate/up (``weight_pair_gate_up``; ``bk``: the schedule's): 256 from H = WPAIR_K256_H at
    block_m <= 32 (5 stages instead of 2: with ``short_down_smem`` up to 2.3% faster at M = 8-1024, see there); at
    block_m 64 0.994-1.013x the time, at H = 1024 1.02-1.04x."""
    return 256 if h >= WPAIR_K256_H and bm <= 32 else bk


def short_down_smem(m, h, i, bm, wpair, cta_smem):
    """The shared memory the short batches' down GEMM on the ordinary weights fits its stages to (by die:
    ``schedule_die.die_cta_smem``; ``wpair``: ``weight_pair_down``), sm_107a's 327 KB for:

    - the weight pairs at block_m <= 32 (K 128) from H = WPAIR_K256_H: 16 stages instead of 10. With
      ``weight_pair_gate_up_k``'s K tiles 0.977-1.007x the time at block_m <= 32 on the test set's six shapes with
      H >= 2048 (M = 8-1024; per-token and per-tensor, both finalize settings: 44 cells each, geometric mean
      0.991-0.994), the down's part 0.3-1.3% at M = 8-32; at block_m 64 (K 512, 3 stages instead of 2) up to 1.1%
      slower;
    - the grouped down before its weight pairs (M < WPAIR_DN_M at I >= WPAIR_DN_I; block_m 16, K 512) from M = 2:
      7 stages instead of 5, 0.970-1.005x the time at M = 2 and 4 on the seven shapes with I >= 1024 (H = 1024-8192),
      at M = 1 0.970-1.013x.

    Else ``cta_smem``."""
    if wpair:
        return SM107_CTA_SMEM if h >= WPAIR_K256_H and bm <= 32 else cta_smem
    return SM107_CTA_SMEM if i >= WPAIR_DN_I and 2 <= m < WPAIR_DN_M else cta_smem


def wide_down_pairs(h, i, bn, k_tail, split=False, fused=False):
    """Long batches on sm_107a: whether the token-major down pairs (``down_pairs``) cover two N tiles of bn = 256
    weight rows per pair tile (``GroupedGemm(wide)``: the activation box read once for 512 weight rows through the
    MMA's A collector, two accumulators in sm_107a's 576 TMEM columns, K 256 and the stages of the 327 KB a CTA can
    use): at I a multiple of 256, without a K tail, and H a multiple of 1024, i.e. an even count of 512-row pair
    tiles per row block. With an odd count (H = 2560, 3584, 4608 at I = 2048, E = 256, topk 8) they were up to 6.4%
    slower in short bursts and 5.1% at the power limit at M = 4096-16384, both finalize settings, where H = 3072
    (six) was 1.6-2.2% faster at M = 16384. By die or over the split layout (``split``): the same multiple of 1024
    (both N tiles in one die's half), with the fused finalize of 2048 (an even count of pair tiles per die and row
    block: DeepSeek V3 and V4.1 Flash, with 7 and 5, were 1.0-1.3% slower fused at M = 16384, per-tensor, two GPUs;
    unfused up to 3.7% faster in short bursts). Fewer bytes from L2 and through the shared-memory operand path per
    FLOP, i.e. less energy, against an epilogue that overlaps the next tile's MMAs only for its second half. On the
    test set's cells with down pairs (M = 4096-16384; per-token and per-tensor, both finalize settings): 0.92-1.02x
    the time in short bursts, 0.96-1.01x at the power limit (geometric mean 0.990-0.996 per mode), most where the
    routes per expert are many (Nemotron 3 Ultra at M = 16384: 0.92-0.93x / 0.96-0.98x). By die over the split
    layout (M = 2048-16384, the same four settings, under those conditions): 0.91-1.003x in short bursts,
    0.95-1.001x at the power limit."""
    mult = 2048 if split and fused else 1024
    return bn == 256 and h % mult == 0 and i % 256 == 0 and not k_tail


def direct_unit(m, n, topk, k, sms, sm_smem):
    """sm_107a: whether the unit direct GEMMs (``schedule.direct_unit_stages`` found room) keep the batch, else the grouped
    path: at most DIRECT_GU_CTAS gate/up CTAs per SM (m x topk x n / 128) and the down GEMM at 3 or more stages
    (``schedule.direct_down_stages``). On Rubin's 212 SMs the direct GEMMs lose to the grouped path where the gate/up's 512 CTAs
    run 3 per SM at 3 stages (5-10% slower unfused, 3-7% fused) or the down GEMM's 640 CTAs fit one wave only at 2
    stages (Qwen3.8 at M = 1: 7-9% slower unfused); they stay faster with 216-256 gate/up CTAs (3-8%) and level at 432
    (fused 2.6% faster). Thresholds from the test set's shapes."""
    return m * topk * (n // 128) <= DIRECT_GU_CTAS * sms and (
        direct_down_stages(m, n, topk, k, sms, sm_smem) >= 3
    )


def _late(name):
    """A ``Rules`` method calling this module's function ``name`` as it is at the call (also a patched one)."""
    return staticmethod(lambda *a, **kw: globals()[name](*a, **kw))


class Rules(schedule.Rules):
    """sm_107a's rules by decision (``schedule.Rules``): the functions above on top of SM100's."""

    # the shared memory a CTA can use (the wide down pairs fill it)
    max_cta_smem = SM107_CTA_SMEM

    def bm32_rpe(self, i):
        """Gated short batches at M <= 1024: block_m 32 (the gate/up gathering its input rows instead of Scatter)
        up to 24 routes per expert at I <= 2048, else 22. Where the plan changes (22-24 routes per expert): 0.975-0.977x
        the time unfused and 0.964-0.967x fused in short bursts (geometric means, per-token and per-tensor input; these
        batches stay below the power limit). At I = 4096 (Muse-Spark at M = 768) 24 was 1.012-1.018x with the fused
        finalize, and 25 (M = 799) 1.014-1.017x; SM100's 26 was 1.015x there unfused and 1.008x on GLM-5.3-Flash
        (I = 2048, uncertain). The I bound rests on Muse-Spark alone: no other gated shape of the test set has
        I > 2048 and reaches 22 routes per expert at M <= 1024."""
        return 24 if i <= 2048 else 22

    def w256(
        self,
        m,
        topk,
        h,
        i,
        total_experts,
        *,
        two,
        gated,
        fused,
        die_w1,
        die_w2,
        die_rules,
    ):
        """Variable-N weight-major pairs only where the gate/up already runs as token-major CTA pairs, at
        I >= 2048 a multiple of 256 and H >= 2048 a multiple of 1024. R = M x topk / all experts (with expert
        parallelism too: the expected routes of each local expert).

        - Low interval, R <= W256_LOW_RPE and H < 8192: the unfused down not by die replaces the token-major down
          pairs, whose MMAs over the padded rows it skips. Nearly full pairs keep the wide pairs' activation reuse.
        - High interval, H >= 4096 and R >= DOWN_PAIR_HIGH_RPE (the unfused down's tighter padding limit, for both
          finalize modes) where the unfused down takes no token-major pairs: the unfused down replaces the
          weight-major pairs that skip empty halves, and the gated gate/up also runs weight-major where both layers
          run by die, for either finalize. The fused down keeps its token-major stores.

        Against the previous plan, whole call, sigmoid top-k routing: the test set's changed cells unfused 0.970x in
        short bursts and 0.945-0.949x at the power limit (geometric means, per-token and per-tensor input), Qwen3.8 at
        M = 16384 split fused 0.99x and 0.86-0.89x; at the intervals' first and last M and 5% beyond, unfused
        0.957-0.958x and 0.932-0.933x, fused (the gate/up by die) 1.006-1.007x and 0.911x. The power limit decides
        where the bursts are slower: by die at H = 4096 up to 1.025x in bursts, 0.88-0.96x at the power limit. The gain
        comes from the skipped padding: with every expert's rows a multiple of 256 the fused gate/up change is
        1.02-1.05x in bursts and 1.01-1.04x at the power limit.

        Bounds from single shapes: H < 8192 from Qwen3.8 (the only H = 8192 shape: 1.001-1.004x at the power limit
        for R = 192-240, up to 1.014x with full pairs at R = 160); 240 from DeepSeek-V4.1-Flash (R = 256 1.006-1.010x
        at the power limit on some GPUs, 0.993x on others; at R = 228-240 the gain at the power limit fades to
        0.996-1.016x first measured, within 1% on repeats)."""
        if not two or i < 2048 or i % 256 or h < 2048 or h % 1024:
            return False, False
        routes = m * topk
        if h >= 4096 and routes >= DOWN_PAIR_HIGH_RPE * total_experts:
            if not self.down_pairs(m, topk, h, i, total_experts, False):
                return gated and die_w1 and die_w2, not fused
        elif (
            not fused
            and not die_w2
            and h < 8192
            and routes <= W256_LOW_RPE * total_experts
        ):
            return False, self.down_pairs(m, topk, h, i, total_experts, False)
        return False, False

    def direct_ok(self):
        """The unit direct path's limits (``direct_unit``; over the split layout ``schedule_die.DieRules.direct_ok``)."""
        return direct_unit

    def down_pairs(self, m, topk, h, i, total_experts, fused):
        """``schedule.down_pairs``, and also where this module's ``down_pairs`` holds."""
        return super().down_pairs(m, topk, h, i, total_experts, fused) or down_pairs(
            m, topk, h, i, total_experts, fused
        )

    def gate_up_w_l2_256(self, h, long, two):
        return not (long and not gate_up_weight_l2_256(h, two))

    two_cta_gate_up = _late("two_cta_gate_up")
    k128 = _late("k128_mmas")
    gate_up_claim = _late("gate_up_claim")
    weight_pair_gate_up = _late("weight_pair_gate_up")
    gate_up_k256 = _late("gate_up_k256")
    gate_up_worker_regs = _late("gate_up_worker_regs")
    long_pdl = _late("long_pdl")
    weight_pair_down = _late("weight_pair_down")
    short_down_smem = _late("short_down_smem")
    wide_down_pairs = _late("wide_down_pairs")
    # sm_107a alone (reached only through the decisions above)
    weight_pair_gate_up_k = _late("weight_pair_gate_up_k")
    weight_pair_down_k = _late("weight_pair_down_k")
