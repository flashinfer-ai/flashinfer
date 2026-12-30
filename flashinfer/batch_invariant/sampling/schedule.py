# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""``lse.row`` config space, ownership maps and placements (the row engine's shape on vocabulary rows).

Pure integer logic shared by the CuTe kernel (trace time), the symbolic tracer and the Lean model. Canonical constants:
``V = 8`` elements per slot, 32 lanes, 256 elements per block, ``Kp = pow2ceil(blocks)``; the flat index of an element
is ``(block * 32 + lane) * 8 + elem`` and the tree is elem (fold) -> block (pairwise) -> lane (pairwise), so the tree
depends on the vocabulary size only -- never on the batch, the config or the device.

Configs: ``threads_per_row`` 32 .. 1024 (one or more warps per row; ``W`` warps own aligned block ranges), rows per
CTA, the vector width, whether the row's fragments stay in registers between the passes (``regs``), are re-read from
global memory (``reread``, L2-hot) or are staged once in shared memory (``smem``), and the cluster size (CTAs per row).
Every member computes the canonical dataflow; ``default_config`` only picks.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import List, Optional

V = 8
LANES = 32
BLOCK = V * LANES  # 256 elements
THREADS = (32, 64, 128, 256, 512, 1024)


def pow2ceil(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def pow2floor(n: int) -> int:
    return 1 << (n.bit_length() - 1) if n >= 1 else 1


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def num_slots(N: int) -> int:
    return -(-N // V)


def num_blocks(N: int) -> int:
    return -(-num_slots(N) // LANES)


def padded_blocks(N: int) -> int:
    """``Kp``: the block count rounded up to a power of two (absent blocks are identity leaves of the pairwise tree)."""
    return pow2ceil(num_blocks(N))


# The bounds of the enumerated configuration space; each is an empirical choice of what the space contains.
KEPT_BYTES_MAX = 512  # the register form is enumerated while a thread keeps at most this many input bytes.
REREAD_MIN_ELEMS = 64  # the re-read form is enumerated where a thread holds at least this many elements.
CLUSTERS = (2, 4, 8, 16)  # the multi-CTA members (one row per cluster).
REREAD_CLUSTER_THREADS = (
    64,
    128,
    256,
    512,
)  # threads per CTA of the re-reading cluster members.
SMEM_BUDGET = (
    200 * 1024
)  # bytes of dynamic shared memory a staged share may take (the exchange buffers come on top).
SMEM_MIN_ELEMS = 64  # the staged form is enumerated where a thread's share is at least this many elements.
VOCAB_COVERED = (
    1 << 21
)  # every vocabulary up to this has a member for every dtype and alignment (an odd fp32 row of
#   2^21 + 1 elements has none: its tree pads to 16384 blocks, a thread of the widest cluster would keep 1 KB of fragments).
LOADS_PER_THREAD_MAX = 1024  # the re-read and staged forms unroll a thread's loads per pass: a member issues at most this
#   many (device-free compile of T32_R1_V1_RR: 256 loads 13 s, 1024 loads 39 s, 2048 loads 2 min, 4096 loads 20+ min, 8192 a
#   compiler crash). The register form is bounded by KEPT_BYTES_MAX, the staged form by SMEM_BUDGET as well.


@dataclass(frozen=True)
class LSEConfig:
    """One kernel configuration. All valid configs compute the canonical dataflow."""

    threads_per_row: int  # 32 .. 1024 per CTA: W = T / 32 warps per row (per CTA)
    rows_per_cta: int = 1
    vec_elems: int = V  # elements per vector load: 1, 2, 4 or 8 (16 bytes at most)
    stage: str = "regs"  # "regs": fragments kept between the passes; "reread": re-read from global (L2-hot); "smem":
    #   the CTA's share of the row staged once in shared memory with cp.async, every pass reading it back
    cluster: int = 1  # CTAs per row (1, 2, 4, 8, 16): CTA c of the cluster owns blocks [c Kp / C, (c + 1) Kp / C) and
    #   the per-lane partials cross the cluster through distributed shared memory (the engine's `cta` factor of the
    #   block digit); the tree is the same, the row is read once per pass

    @property
    def keep_regs(self) -> bool:
        return self.stage == "regs"

    @property
    def warps_per_row(self) -> int:  # W
        return self.threads_per_row // LANES

    @property
    def num_threads(self) -> int:
        return self.threads_per_row * self.rows_per_cta

    def blocks_per_warp(self, N: int) -> int:
        return padded_blocks(N) // (self.warps_per_row * self.cluster)

    def blocks_per_cta(self, N: int) -> int:
        return padded_blocks(N) // self.cluster

    def elems_per_thread(self, N: int) -> int:
        return V * self.blocks_per_warp(N)

    def live_ctas(self, N: int) -> int:
        """The CTAs of a row's cluster that own a block inside ``N`` -- the ones the kernel launches (CTA ``c`` owns blocks
        ``[c Kp / C, (c + 1) Kp / C)``; ``N`` fills more than half its ``Kp`` bucket, so more than ``C / 2`` are live). The
        kernel's host code forms the same number from the runtime ``N``: ``ceil(ceil(N / BLOCK) / (Kp / C))``."""
        return -(-num_blocks(N) // self.blocks_per_cta(N))

    def validate(self, N: int, elem_bytes: Optional[int] = None) -> None:
        """Raise ``ValueError`` unless the config is a well-formed member for vocabulary ``N``; with ``elem_bytes`` the
        staged form is checked against the element size (16-byte vectors on 16-byte rows within the budget) instead of
        the element-size-agnostic lower bound."""
        if self.threads_per_row not in THREADS:
            raise ValueError(f"threads_per_row={self.threads_per_row}")
        if self.vec_elems not in (1, 2, 4, 8):
            raise ValueError(f"vec_elems={self.vec_elems}")
        if self.rows_per_cta < 1 or self.num_threads > 1024:
            raise ValueError(
                f"rows_per_cta={self.rows_per_cta} (num_threads={self.num_threads})"
            )
        if self.cluster not in (1,) + CLUSTERS:
            raise ValueError(f"cluster={self.cluster}")
        if padded_blocks(N) % (self.warps_per_row * self.cluster):
            raise ValueError(
                f"warps_per_row x cluster = {self.warps_per_row} x {self.cluster} does not divide Kp={padded_blocks(N)}"
            )
        if self.stage not in ("regs", "reread", "smem"):
            raise ValueError(f"stage={self.stage}")
        if self.stage == "smem":
            if self.rows_per_cta != 1:
                raise ValueError("smem staging holds one row per CTA")
            if elem_bytes is not None:
                if not self.smem_stage_ok(N, elem_bytes):
                    raise ValueError(
                        f"smem staging needs 16-byte vectors ({self.vec_elems} x {elem_bytes} bytes) on 16-byte rows "
                        f"and a tile within {SMEM_BUDGET} bytes (this one: {self.smem_tile_bytes(N, elem_bytes)})"
                    )
            elif (
                self.smem_tile_bytes(N, 2 if self.vec_elems == 8 else 4) > SMEM_BUDGET
                and self.smem_tile_bytes(N, 1) > SMEM_BUDGET
            ):
                raise ValueError("smem tile over budget")

    def is_valid(self, N: int) -> bool:
        try:
            self.validate(N)
            return True
        except ValueError:
            return False

    def owned_blocks(self, N: int, w: int, c: int = 0) -> range:
        """Blocks owned by warp ``w`` of CTA ``c`` of a row: an aligned, contiguous range."""
        n = self.blocks_per_warp(N)
        base = c * self.blocks_per_cta(N)
        return range(base + w * n, base + (w + 1) * n)

    def smem_tile_bytes(self, N: int, elem_bytes: int) -> int:
        """The staged share of the row (``Kp / C`` blocks of 256 elements) in bytes."""
        return self.rows_per_cta * self.blocks_per_cta(N) * BLOCK * elem_bytes

    def smem_stage_ok(self, N: int, elem_bytes: int) -> bool:
        """cp.async staging needs 16-byte vectors on 16-byte aligned rows and a tile under the budget."""
        return (
            self.vec_elems * elem_bytes == 16
            and (N * elem_bytes) % 16 == 0
            and self.rows_per_cta == 1
            and self.smem_tile_bytes(N, elem_bytes) <= SMEM_BUDGET
        )

    def describe(self) -> str:
        return (
            f"T{self.threads_per_row}_R{self.rows_per_cta}_V{self.vec_elems}"
            + {"regs": "", "reread": "_RR", "smem": "_SM"}[self.stage]
            + (f"_C{self.cluster}" if self.cluster > 1 else "")
        )

    def placement(self, N: int):
        """This config as a :class:`flashinfer.batch_invariant.canon.Placement` of the row reductions: CTA ``c`` of the
        cluster owns blocks ``[c Kp / C, (c + 1) Kp / C)`` and warp ``w`` of it ``[w Kp / (W C), (w + 1) Kp / (W C))``
        within (block = reg x warp x cta), lane = lane, elem = reg."""
        from ..canon import Placement

        self.validate(N)
        return Placement.make(
            {
                "elem": [(V, "reg")],
                "block": [
                    (self.blocks_per_warp(N), "reg"),
                    (self.warps_per_row, "warp"),
                    (self.cluster, "cta"),
                ],
                "lane": [(LANES, "lane")],
            },
            rows_per_cta=self.rows_per_cta,
            vec_elems=self.vec_elems,
            stage=self.stage,
        )


# ---- the group form of the re-reading members (kernel.py) ---------------------------------------------------------------------
# A re-reading member runs its thread's share of `blocks_per_warp` blocks as groups of G blocks in a runtime loop (full groups
# unpredicated, the boundary group predicated, dead groups skipped). G is a property of the member -- never of M or of the
# part -- chosen on the 2026-12 sweeps of both parts (B200, Rubin NVL8): it sets how many loads a thread has in flight and how
# many registers the fragments take (8 G for fp32, 4 G for a packed 16-bit vector), i.e. the CTAs an SM holds.
GROUP_NARROW_VEC = 4  # members with a vector under this many elements take the mixed-width form (the register cost of fp32)
MIX_MAX = GROUP_NARROW_VEC  # elements per piece of the mixed-width form (16 bytes of fp32, 8 bytes of a 16-bit dtype)
GROUP_MIN_BLOCKS = 4  # blocks per thread from which a re-reading member takes the group form (two groups of two)


def vec_pieces(vec: int):
    """The ``(offset, elements)`` pieces of a thread's run of ``V`` elements for a member whose rows are aligned to its vector:
    ``V / vec`` vectors."""
    return [(i * vec, vec) for i in range(V // vec)]


def mix_pieces(a: int):
    """The ``(offset, elements)`` pieces covering a thread's run of ``V`` elements whose first element sits ``a`` elements past
    a ``MIX_MAX``-element boundary: each piece the largest power of two (<= ``MIX_MAX``) that is aligned at its own address
    and stays inside the run. The narrow-vector members (an odd vocabulary: rows start at any element) read and write their
    full groups through these pieces -- 2 to 4 loads / stores per block instead of 8, strictly inside the thread's own run."""
    out, o = [], 0
    while o < V:
        n = MIX_MAX
        while (a + o) % n or o + n > V:
            n //= 2
        out.append((o, n))
        o += n
    return out


def group_blocks(
    cfg: "LSEConfig", N: int, elem_bytes: int, row_output: bool, entropy: bool = False
) -> int:
    """Blocks per group of this member's group form (a power of two, at least 2, at most half the thread's share); 0 when
    it keeps the plain form: the register-kept and staged members, the entropy member's pair backend, and a share of fewer
    than ``GROUP_MIN_BLOCKS`` blocks -- the form needs two groups of two blocks (a one-block group is a radix-one factor,
    which a placement does not carry). Such short shares lie outside the enumerated space (``REREAD_MIN_ELEMS``) and are
    reached through ``config=`` only."""
    kpw = cfg.blocks_per_warp(N)
    if cfg.stage != "reread" or entropy or kpw < GROUP_MIN_BLOCKS:
        return 0
    T = cfg.threads_per_row
    narrow = (
        cfg.vec_elems < GROUP_NARROW_VEC
    )  # the mixed-width form: four class bodies, a register per element
    wide = (
        elem_bytes == 2 and not narrow
    )  # a packed 16-bit vector: half the registers per block
    if row_output:  # three passes, the third stores: 64 fragment registers per group up to 256 threads, 32 beyond
        G = (8 if T <= 256 else 4) * (2 if wide else 1)
        if wide and T == 512:
            G = 16
    elif (
        narrow
    ):  # two passes of a narrow-vector member (four class bodies): short groups
        G = 8
    elif cfg.cluster > 1:
        # two passes of a cluster member (its re-reads come from L2: registers, i.e. CTAs per SM, matter more than loads in
        # flight): 16 loads per group -- 8 blocks of 4-element vectors, 16 of 8-element ones (2026-12-01: the 16-bit picks
        # +11-17 % on the B200 over 8 blocks, -2 % .. 0 on the Rubin NVL8; 32 loads per group lose on both)
        G = 2 * cfg.vec_elems
    else:  # two passes of a single CTA (its re-reads come from memory): long groups, many loads in flight
        G = 32 if T <= 512 else 8 * (2 if wide else 1)
    return min(G, kpw // 2)


def grouped_placement(cfg: "LSEConfig", N: int, G: int):
    """The member's placement with the block digit's register factor split into (G, kpw / G): the same tree (the pairwise
    over a thread's adjacent blocks is the pairwise over its groups of the pairwise within a group), executed as groups."""
    from ..canon import Placement

    kpw = cfg.blocks_per_warp(N)
    if not (G >= 2 and kpw % G == 0 and kpw // G >= 2):
        raise ValueError(
            f"no group form of {cfg.describe()} at N={N} with groups of {G} blocks (a share of {kpw} blocks)"
        )
    return Placement.make(
        {
            "elem": [(V, "reg")],
            "block": [
                (G, "reg"),
                (kpw // G, "reg"),
                (cfg.warps_per_row, "warp"),
                (cfg.cluster, "cta"),
            ],
            "lane": [(LANES, "lane")],
        },
        rows_per_cta=cfg.rows_per_cta,
        vec_elems=cfg.vec_elems,
        stage=cfg.stage,
    )


def max_vec_elems(N: int, elem_bytes: int) -> int:
    """Largest power-of-two vector (<= 8 elements, <= 16 bytes) that keeps row loads aligned."""
    v = 8
    while v > 1 and ((N % v) or (v * elem_bytes > 16)):
        v //= 2
    return v


def all_valid_configs(
    N: int, elem_bytes: int = 2, max_threads: int = 1024
) -> List[LSEConfig]:
    """Every config the test-suite checks for config invariance: the single-CTA members at 1 / 2 / 4 rows per CTA
    (register and re-read staging), the cluster members at one row per cluster, the staged members."""
    out = []
    vmax = max_vec_elems(N, elem_bytes)
    vecs = sorted({vmax, max(1, vmax // 2)})
    for T in THREADS:
        for rows in (1, 2, 4):
            for vec in vecs:
                cfg = LSEConfig(T, rows, vec)
                if cfg.num_threads > max_threads or not cfg.is_valid(N):
                    continue
                e = cfg.elems_per_thread(N)
                if e * elem_bytes <= KEPT_BYTES_MAX:
                    out.append(cfg)
                if e >= REREAD_MIN_ELEMS and e // vec <= LOADS_PER_THREAD_MAX:
                    out.append(LSEConfig(T, rows, vec, stage="reread"))
        for C in CLUSTERS:
            cfg = LSEConfig(T, 1, vmax, cluster=C)
            if (
                cfg.is_valid(N)
                and cfg.elems_per_thread(N) * elem_bytes <= KEPT_BYTES_MAX
            ):
                out.append(cfg)
        for C in (1,) + CLUSTERS:
            cfg = LSEConfig(T, 1, vmax, "smem", C)
            if (
                cfg.is_valid(N)
                and cfg.smem_stage_ok(N, elem_bytes)
                and cfg.elems_per_thread(N) >= SMEM_MIN_ELEMS
                and cfg.elems_per_thread(N) // vmax <= LOADS_PER_THREAD_MAX
            ):
                out.append(cfg)
    return out


def reread_cluster_configs(N: int, elem_bytes: int = 2) -> List[LSEConfig]:
    """The re-reading cluster members (2026-12): one row per cluster, every CTA re-reads its own share of the row. A cluster
    of C CTAs keeps 1 / C of the single-CTA members' rows in flight, so the second and third reads of a row come from L2
    instead of memory; with the group form they lead the register clusters wherever a row is over ~128 KB. Each at the
    row's widest vector and at vector width 1 (the mixed-width form: the same aligned pieces on an aligned row, twice the
    registers -- half the CTAs per SM, which is what a wave of long fp32 rows needs to fit the B200's L2)."""
    out = []
    vmax = max_vec_elems(N, elem_bytes)
    for T in REREAD_CLUSTER_THREADS:
        for C in CLUSTERS:
            for vec in sorted({vmax, 1}, reverse=True):
                cfg = LSEConfig(T, 1, vec, "reread", C)
                e = cfg.elems_per_thread(N) if cfg.is_valid(N) else 0
                if e >= REREAD_MIN_ELEMS and e // vec <= LOADS_PER_THREAD_MAX:
                    out.append(cfg)
    return out


def lse_valid_configs(
    N: int, elem_bytes: int = 2, max_threads: int = 1024
) -> List[LSEConfig]:
    """The configuration space of ``lse.row`` (softmax / log_softmax / logsumexp / log_probs / entropy): the shared space
    :func:`all_valid_configs` plus the re-reading cluster members, for every vocabulary the shared space covers (the cluster
    members do not extend the class's vocabulary coverage, ``VOCAB_COVERED``). The draws, the supports and the speculative
    kernels keep the shared space. No member has more than ``max_threads`` threads per CTA."""
    out = all_valid_configs(N, elem_bytes, max_threads)
    if not out:
        return out
    # `max_threads` bounds every member returned here (the shared enumerator bounds its single-CTA members only)
    return [
        c
        for c in out + reread_cluster_configs(N, elem_bytes)
        if c.num_threads <= max_threads
    ]


def parse_config(desc: str) -> LSEConfig:
    """Inverse of :meth:`LSEConfig.describe` (``T256_R1_V8[_RR|_SM][_C<n>]``)."""
    import re

    m = re.fullmatch(r"T(\d+)_R(\d+)_V(\d+)(_RR|_SM)?(_C(\d+))?", desc)
    if not m:
        raise ValueError(desc)
    stage = {None: "regs", "_RR": "reread", "_SM": "smem"}[m.group(4)]
    return LSEConfig(
        int(m.group(1)), int(m.group(2)), int(m.group(3)), stage, int(m.group(6) or 1)
    )


# ---------------------------------------------------------------------------------------------------- the dispatcher
# The rule's constants are empirical (chosen on SM100 / SM107 parts); one sentence states what each one decides.
BYTES_PER_THREAD = 256  # latency regime: about this many input bytes per thread of a CTA's share of the row.
THREADS_PER_CTA_TARGET = (
    128  # single-CTA rows: rows per CTA = max(1, this / T), at most four.
)
REGS_BUDGET_BYTES = 131072  # fragments stay in registers while kept bytes x threads per CTA stay within this (about half the register file).
CLUSTER_ROWS = 512  # fewer rows than SMs: C = min(MAX_CLUSTER, pow2floor(CLUSTER_ROWS / M)) CTAs per row.
MAX_CLUSTER = 16  # the largest cluster the rule picks.
CLUSTER_MIN_SHARE = 4096  # a CTA's share of a row is at least this many bytes (shorter rows stay single-CTA).
ROW_OUT_SHARE = (
    128 * 1024
)  # throughput regime, three-pass members (a row output): one CTA per this many bytes of the row.
ROW_SCALAR_SHARE = (
    64 * 1024
)  # throughput regime, two-pass members (a row scalar): one CTA per this many bytes of the row.
TP_BYTES_PER_THREAD = (
    512  # throughput regime: about this many input bytes per thread of a CTA's share.
)
TP_MAX_CLUSTER = 8  # throughput regime: at most this many CTAs per row.
TP_PAD_MAX = 0.25  # throughput regime: no cluster while the tree's padding (Kp - blocks) / Kp exceeds this (a cluster's idle
#   CTAs wait at its barriers holding SMs); the three-pass members then take the single-CTA pick below, the two-pass members
TP_PAD_THREADS = (
    512  # ... a single CTA of this many threads re-reading the row from L2 ...
)
TP_PAD_VEC = 4  # ... with vector loads of at most this many elements (the wider vectors lose at that share).


def _clamp_T(T: int, Kp: int) -> int:
    T = min(1024, max(32, pow2ceil(T)))
    while T > 32 and Kp % (T // LANES):
        T //= 2
    return T


def default_config(
    N: int, M: int, elem_bytes: int, sm_count: int, row_output: bool = True
) -> LSEConfig:
    """A closed-form pick (no table). Fewer rows than SMs: a cluster of ``min(16, pow2floor(CLUSTER_ROWS / M))`` CTAs
    per row, ~256 input bytes per thread of each CTA's share. Otherwise one CTA per ``ROW_OUT_SHARE`` (a row output) or
    ``ROW_SCALAR_SHARE`` (a row scalar) bytes of the row, in clusters of up to 8, at ~512 input bytes per thread; or,
    for short rows, one CTA per row with up to four rows per CTA of ~128 threads. Fragments stay in registers while
    they take at most half the register file per thread and are re-read from L2 beyond. Every pick is a member of
    :func:`lse_valid_configs`, so it never changes bits."""
    return _rule(int(N), int(M), int(elem_bytes), int(sm_count), bool(row_output))


def shared_default_config(
    N: int, M: int, elem_bytes: int, sm_count: int, row_output: bool = True
) -> LSEConfig:
    """The class's general rule restricted to the shared space :func:`all_valid_configs`: :func:`default_config` without
    the lse-only rules (the long rows' re-reading clusters, which are not members of the shared space, and the B200
    class's throughput picks). This is the pick another kernel's dispatcher may borrow -- the draw's does -- so that a
    change of the lse rules never moves that kernel's pick."""
    return _rule(int(N), int(M), int(elem_bytes), int(sm_count), bool(row_output), True)


# The B200-class parts (SM100 and SM103) in the throughput regime (the 2026-12-01 whole-space sweep on the B200 at 256 .. 16384 rows x {49155,
# 128256, 131072, 151643, 151936} x bf16 / f32, every member timed, CUPTI kernel time with L2 flushed). The parts disagree
# physically here, so the rule is keyed by the SM count: the B200's 126 MB L2 holds a wave of re-read rows up to ~256 KB, so its
# single-CTA re-read forms lead where the Rubin-class picks are register clusters; its unpadded long fp32 rows want the 8-CTA
# register form of 128-thread CTAs (three per SM; the 256-thread 4-CTA pick compiles to 255 registers = one CTA per SM, 1.2-1.4x
# slower); its padded rows (> 25 % of the tree) want 512 threads re-reading (1.1x over 1024), the two-pass members with 8-byte
# vectors; its odd rows (vector width 1) want 128 elements per thread, re-reading (the register form spills; the cluster picks
# were 1.6-1.7x off at 49155) -- the long odd rows now take the long-row rule below, this one the 64- and 128-block trees; its 1 MB fp32
# rows the 512-thread re-read (the best member there, T128 x 8 CTAs with 1 KB kept per thread, is outside the enumerated space).
# The picks do not depend on M within the regime, so a deployment compiles no more kernels.
# The family is keyed by the SM count, the dispatcher's only part dependence (a forced ``sm_count`` -- another SKU's pick, a
# green-context partition -- takes the same rule), so every part below the bound takes these rules: the SM100 parts (B200
# 148, GB200 152) and the SM103 parts (B300 / GB300), whose picks they are too (a B300 run in the review of #10261: the
# picks 1.8-2.0x over the previous ones, geomean, no cell slower). The Rubin-class parts (SM107) keep the rule below.
B200_FAMILY_SM_MAX = 180
B200_RULE_ROW_BYTES_MIN = (
    128 * 1024
)  # the sweeps' coverage starts here (shorter rows keep the general rule)
B200_F32_CLUSTER_MIN = (
    256 * 1024
)  # fp32 rows from here take the 128-thread register cluster (the 65536-row sweep: C4 1.2-1.5x over the re-read)
B200_CLUSTER_SHARE = (
    64 * 1024
)  # bytes of the row per CTA of that cluster (128 threads x 512 bytes kept): C4 at 256 KB, C8 at 512 KB
B200_V1_ELEMS_PER_THREAD = 128  # odd rows: the thread count that gives this many elements per thread (T128 at 64 blocks, T256 at 128)
B200_V1_KP_MIN = 64  # ... from this many blocks of the padded tree (odd vocabularies over 8192 elements)


# The long rows in the throughput regime, both parts (2026-12-01, the candidate sweeps of the group form at 1024 / 4096 rows x
# {32000 .. 262144, the odd 49155 / 151643} x bf16 / f32 on the B200 and the Rubin NVL8): a
# RE-READING CLUSTER of 128-thread CTAs with about TP_LONG_BLOCKS blocks of the tree per CTA. A cluster of C CTAs keeps 1 / C of
# the single-CTA forms' rows in flight, so the second and third reads of a row come from L2 instead of memory (a three-read
# kernel is otherwise bound by the memory rate of three reads and a write -- where vLLM's Triton kernel sits); only the CTAs
# that own blocks inside N are launched, so a padded tree costs nothing. A CTA's share is ~64 KB of the tree: 64 blocks of
# fp32, 128 of a 16-bit dtype; the narrow-vector members (odd vocabularies, the mixed-width form) take 128 blocks at either
# width. The B200 class caps the cluster at 8 CTAs up to 1024 blocks (16 measured 5-25 % behind at its padded rows) and takes
# 16 for the fp32 rows from 2048 blocks (128 KB per CTA again: 262208 / 524288 x 4096 rows, the 16-CTA members 1.15-1.3x ahead
# of the 8-CTA ones for every op); the Rubin class caps at 16.
# Rows of fewer than TP_LONG_KP_MIN blocks keep the rules below. Constant in M.
#   The B200 class's two-pass members (a row scalar) of fp32 rows from TP_LONG_SCALAR_NARROW_KP blocks take the NARROW-VECTOR
# member of that cluster (the mixed-width form; on an aligned row its loads are the wide member's 16-byte pieces). The rows a
# wave keeps in flight must fit L2 for the second read to come from it: at 128 KB per CTA the wide member's 48 registers admit
# 10 CTAs per SM = ~190 MB in flight against the B200's 126 MB L2, the narrow member's 96 registers admit 5 = ~95 MB
# (2026-12-01, B200, 4096 rows, log_probs: 151936 733 -> 524 us, 262144 1254 -> 900 us, vLLM's kernel 750 / 1300; fewer CTAs
# per SM than that -- 256 / 512 threads of the narrow form -- lose 1.5-2x). At 512 blocks (64 KB per CTA) the wide member's
# wave fits and it leads (492 vs 563 us at 128256). The three-pass members show no such step (their outputs double the bytes
# in flight; the wide member is the best or within noise at all three row lengths), and the Rubin class's 16-CTA clusters
# keep 64 KB per CTA at these rows (its wide pick within 1.00-1.15 of the best member).
#   The two-pass members on aligned rows take this rule only from TP_LONG_SCALAR_KP_MIN blocks. Below it a READ-ONCE register
# cluster exists (512 bytes kept per thread: the earlier rules' pick), and it leads the re-reading cluster up to ~1000-4000
# rows (FlashInfer entries on the B200, main / branch at 256 / 1024 / 4096 / 16384 rows: fp32 65536 0.87 / 0.79 / 1.01 / 1.10,
# fp32 128256 0.83 / 0.92 / 1.09 / 1.08, bf16 128256 0.86 / 0.97 / 1.12 / 1.28 -- 0.87 / 0.95 / 1.15 on 8-byte vectors; the
# rule is constant in M, so those rows keep the earlier pick: no cell there changes against the pre-campaign dispatcher).
#   The single-CTA pick (C <= 2: the 16-bit rows of 256 blocks on the B200 class) takes 8-BYTE vectors there: with an fp32
# output (log_softmax; softmax as vLLM calls it) the 16-byte member trails the pre-campaign register pick by 5-9 % and the
# 8-byte one leads it by 10-20 %; with a 16-bit output the 8-byte member ties the register pick (the 16-byte one leads by
# 8-15 %: the dispatcher does not see the output dtype, so the member that never trails).
TP_LONG_KP_MIN = 256  # blocks of the padded tree (rows over 32768 elements)
TP_LONG_KP_MIN_RUBIN = 512  # ... the Rubin class's aligned rows from here: at 256 blocks its earlier picks lead up to ~2000
#   rows (2026-12-01, Rubin NVL8, fp32 65536 row outputs, main / this rule at 256 / 1024 / 4096 rows: 0.86 / 0.93 / 1.08; the
#   B200 class gains 1.16-1.5x there at every row count; the odd rows gain 1.5-3x on both)
TP_LONG_BLOCKS = 64  # blocks per CTA of an fp32 row: 64 KB
TP_LONG_BLOCKS_NARROW = 128  # ... of a 16-bit row (64 KB again) and of the narrow-vector members (a register per element)
TP_LONG_THREADS = 128  # threads per CTA of the cluster
TP_LONG_SINGLE_THREADS = 256  # ... of the single re-reading CTA where the cluster would be of one or two CTAs
TP_LONG_CLUSTER_MAX_B200 = 8
TP_LONG_CLUSTER16_KP_B200 = 2048  # ... 16 for its fp32 rows from this many blocks
TP_LONG_CLUSTER_MAX = 16
TP_LONG_SCALAR_NARROW_KP = 1024  # the B200 class's two-pass fp32 members take the narrow-vector cluster member from here
TP_LONG_SCALAR_KP_MIN = 1024  # the two-pass members on aligned rows: this rule from here (a read-once register cluster below)


def _rule_tp_long(
    N: int, elem_bytes: int, row_output: bool, vec: int, Kp: int, sm: int, space
) -> Optional[LSEConfig]:
    """The long rows' pick of the throughput regime (a member of the space, or None: the rules below then apply)."""
    if Kp < TP_LONG_KP_MIN:
        return None
    b200 = sm < B200_FAMILY_SM_MAX
    if not b200 and vec >= GROUP_NARROW_VEC and Kp < TP_LONG_KP_MIN_RUBIN:
        return None
    cmax = TP_LONG_CLUSTER_MAX
    if b200 and not (elem_bytes >= 4 and Kp >= TP_LONG_CLUSTER16_KP_B200):
        cmax = TP_LONG_CLUSTER_MAX_B200
    if not row_output and vec >= GROUP_NARROW_VEC and Kp < TP_LONG_SCALAR_KP_MIN:
        return None
    wide_f32 = elem_bytes >= 4 and vec >= GROUP_NARROW_VEC
    C = min(cmax, Kp // (TP_LONG_BLOCKS if wide_f32 else TP_LONG_BLOCKS_NARROW))
    if C <= 2:
        v1 = (
            min(vec, 8 // elem_bytes) if b200 and elem_bytes == 2 else vec
        )  # the B200 class's 16-bit rows: 8-byte vectors
        cfg = LSEConfig(TP_LONG_SINGLE_THREADS, 1, v1, "reread")
        return cfg if cfg.is_valid(N) and cfg in space else None
    cands = [LSEConfig(TP_LONG_THREADS, 1, vec, "reread", C)]
    if b200 and wide_f32 and not row_output and Kp >= TP_LONG_SCALAR_NARROW_KP:
        cands.insert(0, LSEConfig(TP_LONG_THREADS, 1, 1, "reread", C))
    for cfg in cands:
        if cfg.is_valid(N) and cfg in space:
            return cfg
    return None


def _rule_b200_tp(
    N: int,
    elem_bytes: int,
    row_output: bool,
    vec: int,
    Kp: int,
    row_bytes: int,
    space,
) -> Optional[LSEConfig]:
    """The B200-class pick of the throughput regime, or None where the sweeps have no coverage (the general rule then applies).
    Every pick is checked against the space (``None`` otherwise), so membership never depends on this branch."""

    def member(T: int, v: int, stage: str, C: int = 1) -> Optional[LSEConfig]:
        cfg = LSEConfig(T, 1, v, stage, C)
        return cfg if cfg.is_valid(N) and cfg in space else None

    if vec == 1:
        # odd rows: 128 elements per thread, single CTA, re-read. The swept long ones (49155 and up) take the long-row rule
        # before this one is asked; this branch covers the 64- and 128-block trees (8193 .. 32768 elements), measured on the
        # entries at 256 / 1024 / 4096 rows x bf16 / f32: 19011 / 30523 / 32001 1.3-2.4x over the general pick in every
        # cell; 8193 / 10001 / 12289 / 16383 1.04-2.39x in 71 of 72 cells (one at 0.98). Shorter odd vocabularies keep the
        # general rule: this pick loses there (1025 / 2049 / 4097: 0.56-0.92 for the row outputs; 8191: 0.71-0.85 for
        # log_probs).
        if Kp < B200_V1_KP_MIN:
            return None
        return member(_clamp_T(Kp * BLOCK // B200_V1_ELEMS_PER_THREAD, Kp), 1, "reread")
    if row_bytes < B200_RULE_ROW_BYTES_MIN:
        return None
    short_vec = min(
        vec, 8 // elem_bytes
    )  # 8-byte vectors: the two-pass members' best at every swept row length
    if (
        Kp - num_blocks(N)
    ) > TP_PAD_MAX * Kp:  # the padded classes: 512 threads re-reading
        return member(512, vec if row_output else short_vec, "reread")
    C = pow2ceil(
        -(-row_bytes // B200_CLUSTER_SHARE)
    )  # the 128-thread register cluster at 64 KB per CTA
    if elem_bytes >= 4:
        if row_bytes < B200_F32_CLUSTER_MIN:
            return None  # fp32 rows under 256 KB: no coverage
        if C <= 8:
            return member(
                128, vec, "regs", C
            )  # 256 KB rows C4, 512 KB rows C8 (1.2-1.5x over the 256-thread picks)
        return member(
            512, vec, "reread"
        )  # 1 MB rows: the re-read single CTA (the 16-CTA cluster is 1.4x slower)
    if C > 4:  # 16-bit rows beyond 256 KB: the 8-CTA register form
        return member(128, vec, "regs", 8)
    # 16-bit rows up to 256 KB: the 512-thread re-read for the row outputs -- with 8-byte vectors where the kernel skips its dead
    # warps (the 512-block bucket and up: the 8-byte member leads the 16-byte one by 4-7 % at 100000 / 128256 / 131072), the
    # 16-byte ones below (65536: the 16-byte member leads by 1-10 %) -- and the 256-thread 8-byte re-read for the scalars
    if row_output:
        return member(512, short_vec if Kp >= 512 else vec, "reread")
    if Kp >= 512:
        return None  # 2026-12-01: with the group form the register cluster of the general rule leads it there (1.1-1.25x)
    return member(256, short_vec, "reread")


@functools.lru_cache(maxsize=4096)
def _rule_spaces(N: int, elem_bytes: int):
    """The spaces the rule checks its candidates against, enumerated once per (vocabulary, element size) -- they do not
    depend on the row count, and the rule is asked once per distinct row count: the shared space in its enumeration order
    (the last-resort pick is its first minimum) and as a set, and the lse space as a set."""
    shared = all_valid_configs(N, elem_bytes)
    full = shared + reread_cluster_configs(N, elem_bytes) if shared else shared
    return tuple(shared), frozenset(shared), frozenset(full)


@functools.lru_cache(maxsize=65536)
def _rule(
    N: int,
    M: int,
    elem_bytes: int,
    sm: int,
    row_output: bool = True,
    shared_only: bool = False,
) -> LSEConfig:
    vec = max_vec_elems(N, elem_bytes)
    Kp = padded_blocks(N)
    row_bytes = N * elem_bytes
    # the shared space (what the rules below were fitted on) and the lse space (... plus the re-reading cluster members: the
    # long rows' rule)
    shared, space, full_space = _rule_spaces(N, elem_bytes)
    if not shared:
        raise ValueError(
            f"no configuration of the class covers a vocabulary of {N} with {elem_bytes}-byte elements (every vocabulary up "
            f"to {VOCAB_COVERED} is covered; beyond it the row's alignment decides)"
        )

    def staged(T, rows, C):
        cfg0 = LSEConfig(T, rows, vec, cluster=C)
        kept = cfg0.elems_per_thread(N) * elem_bytes
        return LSEConfig(
            T,
            rows,
            vec,
            "regs" if kept * cfg0.num_threads <= REGS_BUDGET_BYTES else "reread",
            C,
        )

    def first_member(T, C):
        if LSEConfig(T, 1, vec, cluster=C).is_valid(N):
            for cand in (
                staged(T, 1, C),
                LSEConfig(T, 1, vec, "regs", C),
                LSEConfig(T, 1, vec, "reread", C),
            ):
                if cand in space:
                    return cand
        return None

    if sm > M:
        C = min(
            MAX_CLUSTER,
            max(1, pow2floor(CLUSTER_ROWS // max(M, 1))),
            max(1, pow2floor(row_bytes // CLUSTER_MIN_SHARE)),
        )
        while C > 1:
            T = _clamp_T(-(-(row_bytes // C) // BYTES_PER_THREAD), Kp // C)
            cand = first_member(T, C)
            if cand is not None:
                return cand
            C //= 2
    else:
        if not shared_only:
            # the lse-only rules (never part of the pick other kernels' dispatchers borrow)
            cand = _rule_tp_long(N, elem_bytes, row_output, vec, Kp, sm, full_space)
            if cand is not None:
                return cand
            if sm < B200_FAMILY_SM_MAX:
                cand = _rule_b200_tp(
                    N, elem_bytes, row_output, vec, Kp, row_bytes, space
                )
                if cand is not None:
                    return cand
        share = ROW_OUT_SHARE if row_output else ROW_SCALAR_SHARE
        C = min(TP_MAX_CLUSTER, max(1, pow2ceil(-(-row_bytes // share))))
        if (Kp - num_blocks(N)) > TP_PAD_MAX * Kp:
            if not row_output:
                cand = LSEConfig(TP_PAD_THREADS, 1, min(vec, TP_PAD_VEC), "reread", 1)
                if cand in space:
                    return cand
            T1 = _clamp_T(-(-row_bytes // TP_BYTES_PER_THREAD), Kp)
            T1 = max(T1, 128) if Kp >= 4 else T1
            single = first_member(T1, 1)
            if single is not None:
                return single
            # no single-CTA member within LOADS_PER_THREAD_MAX (a long odd row): the cluster path below
        while C >= 1:
            T = _clamp_T(-(-(row_bytes // C) // TP_BYTES_PER_THREAD), Kp // C)
            T = max(T, 128) if Kp // C >= 4 else T
            cand = first_member(T, C)
            if cand is not None:
                return cand
            C //= 2
    T = _clamp_T(-(-row_bytes // BYTES_PER_THREAD), Kp)
    rows = 1 if sm > M else max(1, min(4, THREADS_PER_CTA_TARGET // T))
    cfg = staged(T, rows, 1)
    if cfg in space:
        return cfg
    for alt in (
        LSEConfig(T, rows, vec, "regs"),
        LSEConfig(T, rows, vec, "reread"),
        LSEConfig(T, 1, vec, "regs"),
        LSEConfig(T, 1, vec, "reread"),
    ):
        if alt in space:
            return alt
    # no regime candidate is a member (a long odd row whose single-CTA re-read members exceed the loads bound):
    # the member with the fewest loads per thread, then the fewest CTAs per row, then the most threads
    return min(
        shared,
        key=lambda c: (
            c.elems_per_thread(N) // c.vec_elems,
            c.cluster,
            -c.threads_per_row,
        ),
    )


_sm_count_cache: dict = {}


def device_sm_count(device) -> int:
    import torch

    key = torch.device(device).index
    if key not in _sm_count_cache:
        _sm_count_cache[key] = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
    return _sm_count_cache[key]


_ = Optional  # typing re-export for the API module
