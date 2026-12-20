"""The die schedule: whether and how the grouped GEMMs run by die (locality domain) where the weights are split on the
dies' memory (``weights.localize_weights``, ``locality``), on sm_107a (Rubin) and on SM100 / SM103 GPUs whose driver
reports two locality domains (GB200, GB300; cuda-bindings 13.4 reads them). ``CuteMoE`` takes these decisions from
``DieRules`` (``CuteMoE.die_rules``, where the GPU has two locality domains), which gives each of them for the GPU's
architecture; by die the kernels' output bits are those of the ordinary weights (only the fused finalize's order of
adds varies):

- sm_107a: the short batches' weight-major GEMMs by die where the batch reads enough weights, and always over the split
  layout as the only copy (``die_schedule``), at large H with the stages of sm_107a's whole shared memory
  (``die_cta_smem``, ``die_gate_up_stages``), the gate/up at block_m 32 (64 where its K-512 stages keep the device's
  shared memory) up to H 4096 with K tiles of 256 in the device's shared memory (``die_gate_up_k256``); the long
  batches' token-major and CTA-pair GEMMs by die (``die_schedule``), the down 1-CTA after a 1-CTA gate/up at large H
  (``die_long_down``) and its 1-CTA stages at sm_107a's whole shared memory (``die_long_down_smem``); the unit direct
  path over the split layout only within about one wave (``split_direct``). sm_107a's own rules (``schedule_sm107``)
  make their own exceptions by die (its weight pairs, gate/up K tiles and CTA-pair limits take ``die``).
- SM100 / SM103: only the long batches by die, with the tiles, stages and CTA pairs of the ordinary weights
  (``long_by_die``, ``die_gate_up``).
- both: which layers take the split layout as their only copy (``split_layout``), and the tile counters by die
  (``pair_claim_words``, ``DieRules.claim_words``).
"""

from .schedule import GU_PAIR_EXP_RPE, GU_PAIR_PAD_LOW, padded_rows
from .schedule_sm107 import SM107_CTA_SMEM

# with split copies of the weights: the short batches' expected weight bytes per call from which their weight-major
# GEMMs run by die (die_schedule): DIE_MIN_BYTES; DIE_MIN_BYTES_LARGE for experts of at least DIE_LARGE_EXPERT bytes
# (both GEMMs); smaller experts at block_m 64: DIE_MIN_BYTES_BM64. DIE_LARGE_EXPERT also sets which layers take the
# split layout (split_layout) and, on SM100 / SM103, which run by die (long_by_die)
DIE_MIN_BYTES = 250 << 20
DIE_MIN_BYTES_LARGE = 200 << 20
DIE_LARGE_EXPERT = 4 << 20
DIE_MIN_BYTES_BM64 = 300 << 20
# the long batches by die (die_schedule): H of at least DIE_LONG_H, else up to DIE_LONG_RPE routes per expert; above
# that only with the fused finalize and experts of at least DIE_LARGE_EXPERT
DIE_LONG_H = 4096
DIE_LONG_RPE = 256
# the H from which the short batches' weight-major GEMMs by die size their stages for sm_107a's 327 KB
# (die_cta_smem): DIE_SMEM_H with the unfused finalize, DIE_SMEM_H_FUSED (the gate/up only) with the fused one
DIE_SMEM_H = 4096
DIE_SMEM_H_FUSED = 5120
# the short batches' gate/up by die without weight pairs (die_gate_up_stages): from DIE_GU_STAGES_M tokens, or at H of
# at least DIE_GU_STAGES_H at any M
DIE_GU_STAGES_M = 8
DIE_GU_STAGES_H = 6144
# the short batches' gate/up by die at block_m 32 / 64 with K tiles of 256 in the device's shared memory
# (die_gate_up_k256): up to this H
DIE_GU_K256_H = 4096
# with the split layout as the only copy (weights.localize_weights(localize="split")): the direct GEMMs' limit
# (split_direct): gate/up CTAs per SM
SPLIT_DIRECT_CTAS = 1.25
# SM100 / SM103: from this many routes per expert the long batches' gate/up of a non-gated activation reads the split
# layout off-die instead of by die (die_gate_up)
DIE_GU_NONGATED_RPE = 128
# SM100 / SM103: below this H the gated gate/up's CTA pairs by die stay token-major where the pairs' expected fill
# (routes per expert over the expected rows padded to 256) reaches DIE_W256_FILL (die_gate_up_w256)
DIE_W256_H = 5120
DIE_W256_FILL = 0.85


def split_layout(w1_expert_bytes, w2_expert_bytes):
    """Whether ``weights.localize_weights(localize="split")`` puts a layer's weights in the split layout as their only
    copy (each expert's FP4 gate/up and down bytes): experts of at least DIE_LARGE_EXPERT. Smaller experts keep the
    ordinary layout (no copy, no die schedule): theirs reach the die schedule's thresholds only from M = 64 (Cohere
    North-Mini-Code 1.0, Qwen3.6-35B-A3B: 2.2 / 1.5 MiB) and the short batches below read the split layout off-die,
    1.02-1.06x the time of ordinary weights at M = 8-32 and 1.03-1.19x on the direct path at M = 4 (each tile from one
    die's memory, so half the CTAs read theirs from the other die), while the die schedule there was slower still.
    Nemotron 3 Super (2.6 MiB; only its down splits) was within 1.3% at M = 1-4 and runs by die from M = 8."""
    return w1_expert_bytes + w2_expert_bytes >= DIE_LARGE_EXPERT


def pair_claim_words(sms):
    """The claims of a CTA-pair GEMM by die (``GroupedGemm(die)`` with ``two_cta``): 8 words (its rank counters; claims[7]
    takes the peers' unused writes), then one rank slot per pair (claims[8 + pair]). ``CuteMoE`` launches at most two
    CTAs per SM, so at most ``sms`` pairs."""
    return 8 + sms


# sm_107a


def die_schedule(
    m, topk, experts, total_experts, n1, h, i, long, bm, fused=False, split=False
):
    """sm_107a, split copies of the weights on their dies' memory (``weights.localize_weights``) and an SM table
    (``locality.sm_table``): whether a batch's grouped GEMMs run each N half's tiles on the SMs of the die whose memory
    holds it (``GroupedGemm(die)``). ``split``: the weights in the split layout as their only copy (``split_layout``):
    their short batches always by die (below).

    Short batches (the weight-major GEMMs, with per-die tile claiming): where the batch's expected weight bytes (both
    GEMMs, over the expected number of distinct local experts of m * topk uniform routes) reach DIE_MIN_BYTES;
    DIE_MIN_BYTES_LARGE where an expert's weights take at least DIE_LARGE_EXPERT; for smaller experts at block_m 64,
    DIE_MIN_BYTES_BM64.

    Long batches (the token-major and CTA-pair GEMMs, in static per-die lists; ``CuteMoE`` leaves out the 1-CTA down
    after a CTA-pair gate/up, which skips the padding's empty row blocks): where H is at least DIE_LONG_H, or the routes
    per expert m * topk / total_experts are at most DIE_LONG_RPE, or with the fused finalize where an expert's weights
    take at least DIE_LARGE_EXPERT. Measured on the test set (B and at the power limit P, per-token and per-tensor,
    both finalize settings): the shapes of H >= 4096 0.82-0.94x the time of ordinary weights at M = 2048-4096,
    0.93-0.98x at M = 8192 and 0.95-0.98x (P) at M = 16384; at H <= 2048 0.86-0.94x up to 176-256 routes per expert,
    while Cohere North-Mini-Code 1.0 at 512 and more (M >= 8192) was 1.3-4.8% slower, Qwen3.6-35B-A3B at 512 (M = 16384)
    fused 1.3%, Nemotron 3 Ultra unfused at 352-704 (M = 8192-16384) 1.6-3.9% in B (P level to 1.7% faster), its fused
    finalize 0.94-0.98x there. Balancing the static lists by the dies' CTA counts (unequal on some GPUs: 104 / 108 SMs)
    made those cells slower still: the tiles moved to the other die read its memory.

    Measured on the test set (unfused per-token, B; the same in fused and per-tensor): 0.76-0.90x the time of ordinary
    weights from M = 4-16 on, on the shapes above 2 GB of weights (most at 0.77-0.80x), 0.87-0.96x on Nemotron 3 Super
    and Qwen3.6-35B-A3B from M = 8 / 64, 0.95-0.96x on Cohere North-Mini-Code 1.0 at M = 256. Below the thresholds the
    latency-bound batches were up to 24% slower (Cohere North-Mini-Code 1.0 and Qwen3.6-35B-A3B at M = 8-16, Nemotron 3
    Super at M = 1-4 (217 MiB at M = 4: 1.3-1.7% slower)), while M = 1 of Nemotron 3 Ultra (215 MiB, 10 MiB per expert)
    and Qwen3.8-2.4T (238 MiB) were 5% and 2% faster: hence the lower threshold for large experts. Cohere North-Mini-Code
    1.0 at block_m 64 (M = 384-768, all its 288 MiB): 1.6-2.1% slower (fused, per-tensor; level unfused), hence
    DIE_MIN_BYTES_BM64 (Qwen3.6-35B-A3B at block_m 64, 384 MiB: 0.94x). The thresholds are tuned on these shapes; the
    gain depends on the memory system: one GPU gave 0.84x where the others gave 0.77x, and the same code's split
    weights ran 3-8% faster on one cluster than on another (by die, the gate/up GEMMs of M = 64-1024 read 16.9-18.1 TB/s
    of the dies' 18.4 TB/s, against 12.7-13.9 TB/s over the ordinary weights)."""
    per_expert = n1 * h // 2 + h * i // 2
    if split and not long and per_expert >= DIE_LARGE_EXPERT:
        # the split layout's short batches outside the thresholds below would read it off-die (each tile from one
        # die's memory): by die they were 0.98-1.03x the time of ordinary weights against 1.02-1.04x off-die
        # (GLM-5.3-Flash M=2, Muse-Spark M=1); at or above the thresholds the same as the copy's
        return True
    if long:
        return (
            h >= DIE_LONG_H
            or m * topk <= DIE_LONG_RPE * total_experts
            or (fused and per_expert >= DIE_LARGE_EXPERT)
        )
    expected = experts * (1.0 - (1.0 - 1.0 / total_experts) ** (m * topk)) * per_expert
    if per_expert >= DIE_LARGE_EXPERT:
        return expected >= DIE_MIN_BYTES_LARGE
    return expected >= DIE_MIN_BYTES and (bm <= 32 or expected >= DIE_MIN_BYTES_BM64)


def split_direct(m, n, topk, k, sms, sm_smem):
    """With the split layout as the only copy (``split_layout``): whether the unit direct path keeps a batch (on top of
    ``direct_unit``): at most SPLIT_DIRECT_CTAS gate/up CTAs per SM (m x topk x n / 128), else the grouped path, whose
    short batches run by die (``die_schedule(split)``). Not a limit of the per-token direct path (512 <= I <= 768,
    ``select_schedule`` takes it at M <= 4 before ``direct_ok``): with split weights (experts of at least
    DIE_LARGE_EXPERT: H >= 3840 at I = 768, H >= 5632 at I = 512) it stays direct through M = 4 whatever its CTA count;
    not measured, as no test shape splits there, and its grouped replacement would change the intermediate's
    quantization (block scales only instead of per token). The direct GEMMs read each 128-row tile from one die's memory:
    in about one wave (216-256 CTAs: DeepSeek-V3 / V4.1-Flash / GLM-5.3-Flash at M = 1) 0.98-1.00x the time of ordinary
    weights, in two (432: DeepSeek-V4.1-Flash at M = 2) 1.08-1.11x, where the grouped path by die was 0.95-1.00x (and
    1.02-1.14x at M = 1)."""
    return m * topk * (n // 128) <= SPLIT_DIRECT_CTAS * sms


def die_cta_smem(h, cta_smem, down, fused):
    """The shared memory the short batches' weight-major GEMMs by die (``die_schedule``; ``down``: the down, else the
    gate/up) fit their stages to: sm_107a's 327 KB (the device attributes report 227 KB; past 256 KB the MMA
    descriptors need address bits 14-15) for more weight stages in flight from the die's own memory (the gate/up as
    weight pairs 5 -> 8 stages of K 256, the down's 11 -> 16 of K 128):
    - unfused finalize, H of at least DIE_SMEM_H: both GEMMs, up to 5.7% faster (at H 1024-2048 level to 2% slower);
    - fused finalize: the gate/up from DIE_SMEM_H_FUSED, up to 3.6% faster; at H 4096 it was up to 1.4% slower, and the
      fused down 0.2-0.7% slower at every H;
    else ``cta_smem``."""
    if fused:
        return SM107_CTA_SMEM if not down and h >= DIE_SMEM_H_FUSED else cta_smem
    return SM107_CTA_SMEM if h >= DIE_SMEM_H else cta_smem


def die_gate_up_stages(m, h):
    """Short batches by die (``die_schedule``): whether the weight-major gate/up without weight pairs fits its stages to
    ``die_cta_smem`` (K 256 at block_m 16: 8 -> 14 stages at 327 KB; K 512 for gated shapes, ``gate_up_k256``: 4 -> 7)
    rather than keeping the stage count of
    ``gate_up_k256`` / ``pick_tiles``. From DIE_GU_STAGES_M tokens 1-5.8% faster on the gated shapes with H of 4096 and
    more (level at H 2048); at M = 2-4 2-5% faster at H 7168 / 8192 (DeepSeek V3, Qwen3.8-2.4T) but up to 2% slower at
    H 4096 / 5120 (GLM-5.3-Flash, Muse-Spark, DeepSeek V4.1 Flash), hence DIE_GU_STAGES_H."""
    return m >= DIE_GU_STAGES_M or h >= DIE_GU_STAGES_H


def die_gate_up_k256(bm, k512_smem, cta_smem, h):
    """Short batches by die (``die_schedule``): whether the weight-major gate/up without weight pairs takes K tiles of
    256 with the most stages of the device's shared memory (``cta_smem``) instead of its K tiles of 512 with the stages
    of ``k512_smem`` (``die_cta_smem`` where ``die_gate_up_stages``, else ``cta_smem``): at H up to DIE_GU_K256_H, at
    block_m 32, and at block_m 64 where ``k512_smem`` is not above ``cta_smem``. A CTA above the device's 227 KB runs in
    sm_107a's oversized shared-memory mode, which leaves no L1 data cache: the gated shapes' block_m 32 gate/up has 6
    stages of K 512 in 294-296 KB there, and 9 of K 256 in 222-226 KB here, 0.984-1.000x the time (GLM-5.3-Flash,
    Muse-Spark); within 227 KB the finer stages keep more weights in flight (Nemotron 3 Ultra at block_m 32 / 64:
    4 -> 8-9 / 3 -> 7 stages, 0.980-0.995x at M = 256-1025; GLM-5.3-Flash and Muse-Spark fused at block_m 32 / 64,
    whose K-512 stages keep 227 KB: 0.979-0.996x). Both finalize settings, per-token and per-tensor input; the same
    output bits. Above DIE_GU_K256_H the longer K loops want the weights in flight more than the L1: 1.6-2.4% slower
    (DeepSeek V3, Qwen3.8-2.4T; 0.989-1.000x on a GPU whose dies differ in SM count), DeepSeek V4.1 Flash
    0.996-1.006x. At block_m 64 with 327 KB (5 stages of K 512 in 282 KB) K 256 was 1.003-1.014x the time in 227 KB
    (fewer weights in flight) and 1.003-1.008x in 327 KB; at block_m 16 neither was better everywhere (0.984-1.018x
    in 227 KB, 0.999-1.019x in 327 KB)."""
    return h <= DIE_GU_K256_H and (bm == 32 or (bm == 64 and k512_smem <= cta_smem))


def die_long_down(h, two):
    """Long batches by die (``die_schedule``): whether the down GEMM keeps the token-major CTA pairs that ``down_pairs``
    / ``schedule.down_pairs`` give it. At H of at least DIE_LONG_H after a 1-CTA gate/up (``two`` False: fewer than
    GU_PAIR_DIE_RPE routes per expert) it gives them up: with the fused finalize for the 1-CTA token-major down
    (``die_long_down_smem``), 1.6-4.4% faster; unfused for the weight-major down, as CTA pairs where ``two_cta_down``
    holds (DSV3 and Muse-Spark at M=4096, DSV4.1 Flash at M=8192: 3.6-5% faster), else 1-CTA (``die_long_down_smem``).
    At H = 1024 (Nemotron 3 Super) giving them up was 2.5% (fused) and 11% (unfused) slower."""
    return two or h < DIE_LONG_H


def die_long_down_smem():
    """Long batches by die: the shared memory the 1-CTA down GEMM (token-major with the fused finalize, at bn 256;
    weight-major unfused) fits its stages to: sm_107a's 327 KB (``die_cta_smem``). Fused: 4 stages of K 256 at bn 256
    (instead of 5 of K 256 at bn 128), 1.5-4.4% faster at M = 2048-4096 on the shapes of I >= 2048 (bn 128 with 4 stages
    of K 512 was up to 1.8% slower); at I <= 1024 (bn 256) 1.7-4.2% faster. Unfused: 1.5-3.9% faster at M = 1024-4096.
    The CTA pairs keep the device's 227 KB (their stages at 327 KB were 2-5% slower)."""
    return SM107_CTA_SMEM


# SM100 / SM103


def long_by_die(
    m, topk, experts, total_experts, n1, h, i, long, bm, fused=False, split=False
):
    """SM100 / SM103: whether a batch's grouped GEMMs run by die (``die_schedule`` on sm_107a): the long batches (the
    token-major GEMMs, the CTA pairs, the weight-major down) of experts of at least DIE_LARGE_EXPERT (as
    ``split_layout``: the split copies of smaller ones, "copy", stay unused; Cohere North-Mini-Code 1.0 and
    Qwen3.6-35B-A3B, 2.2 / 1.5 MiB, were 1.00-1.04x the time by die), each die's tiles in a static list
    (``GroupedGemm(die)``) with the tiles, stages and CTA pairs of the ordinary weights.

    There a die's own memory answers in about 0.62-0.64x the time of the other's but streams no faster; by die the traffic
    between the dies' L2 caches nearly vanishes (gate/up 4.2 -> 0.3 GB on DeepSeek V3 at M = 8192), which saves
    energy: at the power limit the SM clock runs 8-27% higher at the same power. Measured on the test set's six
    shapes with experts of at least 4 MiB (``split_layout``; per-token and per-tensor input, both finalize settings),
    the split layout against the ordinary weights at M = 2048-16384: GB300 0.94-0.995x in short bursts, 0.93-0.999x at
    the power limit (Qwen3.8-2.4T at M = 16384 unfused 1.01-1.025x in short bursts, level at the power limit); GB200
    0.90-1.00x in both. The gain is energy, so it is largest at the power limit (geometric mean over the cells that
    reach it, M >= 2048 and a few at 1024: about 0.97x on GB300, 0.955x on GB200; over M = 1-16384 in short bursts
    0.993-0.997x). The split layout itself costs the short batches and the direct path (read off-die, below):
    0.99-1.01x at M = 8-1024, up to 1.025x at M <= 4.

    Not by die:
    - the short batches: at M = 2-8 1-5% slower (bound by the weights' DRAM traffic with many bytes in flight: the own
      die's lower latency does not help), at M = 16-2048 level;
    - the gate/up of a non-gated activation from DIE_GU_NONGATED_RPE routes per expert (``die_gate_up``);
    - after a CTA-pair gate/up, a down other than the token-major CTA pairs: it skips the empty row blocks of the
      pairs' padding (``GroupedGemm(skip_empty)``), which the per-die tile lists do not.
    Each die takes half of the tiles: by die both dies' throughput is about equal (80 or 72 SMs), so lists balanced by
    the dies' SM counts were slower (the larger die ended last).

    Here the 1-CTA long down by die keeps the device's shared memory and the default bn (``DieRules.long_down_smem``,
    ``DieRules.long_down_bn``), and after a 1-CTA gate/up the down keeps its CTA pairs (``DieRules.long_down``):
    sm_107a's choices there were up to 15% slower with the fused finalize."""
    return long and n1 * h // 2 + h * i // 2 >= DIE_LARGE_EXPERT


def die_gate_up(m, topk, total_experts, gated):
    """SM100 / SM103, by die (``long_by_die``): whether the long batches' gate/up runs by die too: gated, or below
    DIE_GU_NONGATED_RPE routes per expert. Nemotron 3 Ultra's gate/up (L2-bound: about 17 TB/s from L2 at M = 16384)
    runs each die's tiles slower by die (each die's throughput levels whatever its SM count), the whole call 1.01-1.05x
    at M = 4096-16384; over the split layout off-die (only its down by die) level or faster. At M = 2048 (88 routes per
    expert) by die is faster."""
    return gated or m * topk < DIE_GU_NONGATED_RPE * total_experts


def die_gate_up_w256(m, topk, h, total_experts):
    """SM100 / SM103, by die (``long_by_die``, ``die_gate_up``): whether the gated gate/up's CTA pairs run weight-major
    over each pair's live rows (``schedule.Rules.gate_up_w256``, with its pair table and ``gate_up_w256_pairs``) as
    without the dies: at H of at least DIE_W256_H, and below it where the pairs' expected fill (routes per expert over
    the expected rows padded to 256, ``padded_rows``) is under DIE_W256_FILL; else token-major. Against the
    token-major pairs by die over the split layout (the whole call; per-token, both finalize settings): from the first
    routes per expert of the pairs' range (over the pair table) 0.88-0.96x the time in short bursts and 0.85-0.91x at
    the power limit, in the H >= 5120 gaps of ``two_cta_gate_up`` 0.95-1.005x and 0.92-0.97x, elsewhere 0.96-1.01x
    and 0.96-1.00x. At H = 4096 with pairs about full the weight-major MMAs save little and the activation scales'
    extra pass costs: GLM-5.3-Flash at M = 8192 (a fill of 0.87) 1.01x in both, at M = 16384 (0.89) 1.01x in short
    bursts, Muse-Spark at M = 7168 (0.86) 1.005x at the power limit; at fills of 0.78-0.83 level in short bursts (up
    to 1.01x per-tensor) and faster at the power limit (measured on these two shapes)."""
    return h >= DIE_W256_H or m * topk / total_experts < DIE_W256_FILL * padded_rows(
        m, topk, total_experts, 256
    )


class DieRules:
    """The die decisions ``CuteMoE`` takes where the GPU has two locality domains (``CuteMoE.die_rules``), each for its
    architecture: sm_107a's (``sm107``) or SM100 / SM103's (``sm103``: SM103's exceptions); ``device_smem`` the device's
    shared memory per CTA."""

    def __init__(self, sm107, device_smem, sm103=False):
        self.sm107, self.device_smem, self.sm103 = sm107, device_smem, sm103
        # the long batches' 1-CTA token-major down by die (long_down_smem): sm_107a bn 256, else the default
        self.long_down_bn = 256 if sm107 else None

    @staticmethod
    def claim_words(sms):
        """The tile counters (Int32), also by die (GroupedGemm(die)): the 1-CTA GEMMs' blocks of 6 at 8 (gate/up) and 16
        (down), the CTA pairs' blocks of ``pair_claim_words`` from 32 (gate/up, then down)."""
        return 32 + 2 * pair_claim_words(sms)

    def direct_ok(self, ok):
        """With the split layout as the only copy: the unit direct path's limit (``select_schedule(direct_ok=)``) on top
        of the rules' ``ok``: on sm_107a ``split_direct`` too."""
        if not self.sm107:
            return ok
        return lambda m, n, topk, k, sms, sm_smem: ok(
            m, n, topk, k, sms, sm_smem
        ) and split_direct(m, n, topk, k, sms, sm_smem)

    def by_die(self, m, topk, experts, total_experts, n1, h, i, long, bm, fused, split):
        """Whether a GEMM over weights split on their dies' memory runs by die (``die_schedule`` / ``long_by_die``)."""
        f = die_schedule if self.sm107 else long_by_die
        return f(m, topk, experts, total_experts, n1, h, i, long, bm, fused, split)

    def gate_up(self, m, topk, total_experts, gated):
        """By die (``by_die``), whether the gate/up runs by die too: always on sm_107a, else ``die_gate_up``."""
        return self.sm107 or die_gate_up(m, topk, total_experts, gated)

    def w256_low_band(self, m, topk, total_experts):
        """SM103, by die: whether both w256 GEMMs keep the form they take without w256 where the w256 range reaches
        below the token-major gate/up pairs (under GU_PAIR_EXP_RPE routes per expert, expected rows padded to 256 above
        GU_PAIR_PAD_LOW times those padded to 128: 128-130 routes per expert), where about half of the experts' pairs
        hold a single 128-row block. There the w256 GEMMs by die measured slower on SM103 (the whole call 1.02-1.04x
        in short bursts and 1.01-1.03x at the power limit, the gate/up's share the larger; DeepSeek V3, DeepSeek-V4.1
        Flash, Qwen3.8-2.4T, both input scales and finalize settings); from where the token-major pairs start, 0.89-0.98x
        in both. SM100 keeps them (faster at the power limit)."""
        return (
            self.sm103
            and m * topk < GU_PAIR_EXP_RPE * total_experts
            and padded_rows(m, topk, total_experts, 256)
            > GU_PAIR_PAD_LOW * padded_rows(m, topk, total_experts, 128)
        )

    def gate_up_w256(self, m, topk, h, total_experts):
        """By die (``by_die`` and ``gate_up``), whether the gated gate/up's CTA pairs run weight-major as without the
        dies on SM100 / SM103 (``schedule.Rules.w256``). On sm_107a ``schedule_sm107.Rules.w256`` decides both layers."""
        return not self.sm107 and die_gate_up_w256(m, topk, h, total_experts)

    def cta_smem(self, h, cta_smem, down, fused):
        """The shared memory the short batches' weight-major GEMMs by die fit their stages to (``die_cta_smem``;
        SM100 / SM103: the device's)."""
        return die_cta_smem(h, cta_smem, down, fused) if self.sm107 else cta_smem

    def long_down(self, h, two):
        """Long batches by die: whether the down GEMM keeps its token-major CTA pairs (``die_long_down``; SM100 /
        SM103: yes)."""
        return die_long_down(h, two) if self.sm107 else True

    def long_down_smem(self):
        """Long batches by die: the 1-CTA down GEMM's shared memory (``die_long_down_smem``; SM100 / SM103: the
        device's)."""
        return die_long_down_smem() if self.sm107 else self.device_smem

    def gate_up_stages(self, m, h):
        """Short batches by die: whether the gate/up without weight pairs refits its stages (``die_gate_up_stages``;
        SM100 / SM103 never run them by die)."""
        return self.sm107 and die_gate_up_stages(m, h)

    def gate_up_k256(self, bm, k512_smem, cta_smem, h):
        """Short batches by die: whether the gate/up without weight pairs takes K tiles of 256 (``die_gate_up_k256``;
        SM100 / SM103 never run them by die)."""
        return self.sm107 and die_gate_up_k256(bm, k512_smem, cta_smem, h)
