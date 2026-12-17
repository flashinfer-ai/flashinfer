# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
r"""cutedsl: the Qwen 3.5 GDN decode step as one persistent, warp-specialized CuTe DSL kernel for SM100, in two
variants: the BA-projection kernel (``cutedsl_gdn_kernel``, ``CuteDslGdn``) computes b and a from ``hidden`` and
``ba_weight``; the ba-input kernel (``cutedsl_gdn_ba_input_kernel``, ``CuteDslGdnBaInput``) reads them precomputed from
``ba`` ([batch_size, 2 num_heads_v] BF16). Both run the same code (``_gdn_cta``) apart from where b and a come from.

Per token and V head (the block's semantics, ``README.md``): BA projection ``ba = hidden ba_weight^T`` (BF16), causal
conv1d + SiLU of the q / k / v channels (conv state updated in place), q / k L2 norm (q times 1/sqrt(128)), the gated
delta rule on the FP32 SSM state (updated in place), gated RMSNorm of the BF16 core output with SiLU(z) or sigmoid(z)
(``KernelConfig.sigmoid_gate``), and one output: the BF16 normed value y, or its static FP8 E4M3 quantization (the
element type of ``out``). A token whose slot is <= 0 is padding: zero output, no state written (direct state and pair
tiles load slot 0's tiles for it and discard them; the other paths read no state for it).

Geometry: 16 K heads, head dims 128, conv kernel 4; ``num_heads_v`` = 16 R V heads with R = 2 (32 V heads,
Qwen3.6-35B-A3B and Qwen4-35B-A3B) or R = 3 (48 V heads, Qwen3.8-27B); the BA-projection kernel: ``d_model`` any
multiple of 256.

Work. Each (token, v_head) (index token_v_head = token num_heads_v + head_v) has two state tiles (tile t = head_dim_v
rows 64 t .. 64 t + 63 x 128 head_dim_qk, FP32, 32 KB), both run by the compute warpgroup. A claim is either a whole
(token, qk_head) (qk_head = head_v / R): its R (token, v_head)s in one CTA, which reads the q / k conv history,
convolves it once (with the first (token, v_head)) and writes the new history; or a single (token, v_head), which
convolves its (token, qk_head)'s q / k itself, so the R (token, v_head)s of a (token, qk_head) may be R readers on R
CTAs: they take an atom.inc ticket per (token, qk_head) once their history copy landed, the last reader (ticket R - 1)
writes the new history, and the ticket wraps to 0, ready for the next launch. Claims below `token_qk_head_claims` (a
launch argument chosen by the host from the batch size) take a whole (token, qk_head). Each (token, v_head) writes its
own v history.

Per (token, v_head) the load warp brings into one input stage its v, z, their conv weights and v history, and with the
first (token, v_head) of a (token, qk_head) (every single claim) the q, k, their weights and history; then the 2 state
tiles into the state ring (tile t of the c-th (token, v_head) in ring slot 2 c + t). The BA warps compute b and a (the
CTA's first (token, v_head) without waiting for the load warp); the ba-input kernel has no BA warps: the load warp also
copies the token's b and a from ``ba`` into the input stage, and the v helper reads them there. The q/k helper
convolves and normalizes q / k into the q/k ring; the v helper convolves v, copies z and computes the gates into the
operand ring, and runs the gated RMSNorm (and FP8 quantization) once the 128 core outputs are in the head ring.

Warps (BA-projection kernel: 12, 384 threads; one CTA per SM):
  0      load: slot table, mbarrier inits, the bulk copies of each (token, v_head)'s inputs and tiles, CLC claims
  1      q/k helper: q / k conv + L2 norm into the q/k ring
  2      store: the tiles and the new conv history back to global memory (bulk copies), the q / k history tickets
  3      v helper: v conv, z, gates into the operand ring; gated RMSNorm (+ FP8) of each (token, v_head)
  4-7    compute warpgroup: the delta rule on both tiles of every (token, v_head), in place
  8-11   BA warpgroup: b and a of each (token, v_head), BA warp w taking the 256-element steps w, w + 4, .. of d_model
The ba-input kernel: warps 0-7 as above (8 warps, 256 threads); direct state without pairs: warps 4-7 and 8-11 are two
compute warpgroups, one tile each.

Rings (shared memory, mbarrier hand-offs):
  state    state_stages x 32 KB         load -state_full-> compute -state_written-> store -state_empty-> load
  input    input_stages x 6400 B        load -input_meta-> BA warps -ba_full-> v helper; load -input_full-> helpers
           (ba-input: + b and a)        -input_written-> store -input_empty-> load (ba-input: no input_meta, ba_full)
  operand  operand_stages (v, z, gates) v helper -operand_full-> compute, norm -operand_empty-> v helper
  q/k      qk_stages x 1 KB             q/k helper -qk_full-> compute (its v heads) -qk_empty-> q/k helper
  head     head_stages x 128 BF16       compute -head_full-> v helper -head_empty-> compute

Scheduling: cluster launch control; the grid has one CTA per claim, CTA k < SMs holds claims k, k + SMs, ... below
static_claims x SMs, the rest one claim each; a CTA claims the next claim (try_cancel) with its claim's first
(token, v_head).

Small batch sizes (the ba-input kernel; the host picks the path from the batch size, ``KernelConfig.direct_state`` and
``pair_tiles``). Direct state (the BS 3-4 optimization), while every claim is a single (token, v_head) and they fit in
one CTA per SM (35B: BS up to 4, 27B: up to 3): one (token, v_head) per CTA and no state ring; two compute warpgroups
(warps 4-7, 8-11; 384 threads) each load tile w of the state from global memory into registers at kernel start,
overlapping the input loads and the conv, run the delta rule, and store the tile back to global memory once the norm is
done. Pair tiles (the BS 1-2 optimization), while two CTAs per (token, v_head) fit (35B: BS up to 2, 27B: 1): direct
state on a cluster of two CTAs per (token, v_head), CTA rank r with one compute warpgroup on tile r (256 threads), so
each SM moves half the state; both CTAs run the helpers, rank 0 writes the conv history once rank 1's copy of it
landed (peer_read, a remote arrive), and the norm's sum of squares of each half goes to the peer by st.async
(pair_full).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from flashinfer.cute_dsl.fp4_common import get_ptr_as_int64

# ---------------------------------------------------------------- geometry shared by both served models
NUM_HEADS_QK = 16
HEAD_DIM = 128  # head_k_dim = head_v_dim
KEY_DIM = NUM_HEADS_QK * HEAD_DIM  # 2048 conv channels of q, then 2048 of k
CONV_WIDTH = 4
CONV_STATE_LEN = CONV_WIDTH - 1
BF16_BYTES = 2
FP32_BYTES = 4
HEAD_STATE_ELEMENTS = HEAD_DIM * HEAD_DIM  # FP32 state of one V head

# ---------------------------------------------------------------- tiles and input stages
TILE_ROWS = 64  # head_dim_v rows of a state tile
TILE_ELEMENTS = TILE_ROWS * HEAD_DIM
TILE_BYTES = TILE_ELEMENTS * FP32_BYTES  # 32 KB
# a (token, v_head)'s tiles go through the state ring in order, tile 0 then tile 1
TILES_PER_HEAD = 2
STAGE_CHANNELS = 3 * HEAD_DIM  # q | k | v of one (token, v_head)
# a helper lane converts one block of 8 channels (one 16-B vector)
CHANNELS_PER_LANE = 8
# 48: blocks 0-15 q, 16-31 k, 32-47 v
CHANNEL_BLOCKS = STAGE_CHANNELS // CHANNELS_PER_LANE
V_FIRST_BLOCK = 32
V_BLOCKS = HEAD_DIM // CHANNELS_PER_LANE  # 16: the v helper's lanes 0-15
STAGE_CONV_ELEMENTS = STAGE_CHANNELS * CONV_STATE_LEN  # 1152 BF16
STAGE_WEIGHT_ELEMENTS = STAGE_CHANNELS * CONV_WIDTH  # 1536 BF16
HEAD_BYTES = HEAD_DIM * BF16_BYTES  # one head's q, k, v or z
HEAD_CONV_BYTES = HEAD_DIM * CONV_STATE_LEN * BF16_BYTES
HEAD_WEIGHT_BYTES = HEAD_DIM * CONV_WIDTH * BF16_BYTES
# conv pool layouts: [slot][channel][tap], [slot][tap][channel]
CONV_DIM_FIRST, CONV_CHANNEL_LAST = 0, 1

# ---------------------------------------------------------------- threads
WARP_THREADS = 32
WARPGROUP_THREADS = 128
WARPS_PER_WARPGROUP = 4
LOAD_WARP, QK_HELPER_WARP, STORE_WARP, V_HELPER_WARP = 0, 1, 2, 3
FIRST_COMPUTE_WARP = 4
# the BA-projection kernel: compute warps 4-7, BA warps 8-11 (BA warp w sums the d_model steps w, w + 4, ..)
FIRST_BA_WARP = FIRST_COMPUTE_WARP + WARPS_PER_WARPGROUP  # 8
BA_WARPS = 4
CTA_THREADS = (FIRST_BA_WARP + BA_WARPS) * WARP_THREADS  # 384
# the ba-input kernel: no BA warps (256 threads; direct state without pairs: compute warps 4-11, 384 threads)
HELPER_THREADS = 2 * WARP_THREADS
# With the state ring one compute warpgroup runs every tile. Two (each on half the rows of every tile, or on a tile
# each) were measured no faster at 27B and 35B, BS 1-128, and slower in 3 and 7 of the 16 cells. Direct state
# without pairs runs two, one tile each.
# compute thread: a row group of 8 threads owns ROWS_PER_GROUP rows of a tile; thread lane_in_group owns, per row, the
# 4 quads head_dim_qk 32 j + 4 lane_in_group .. + 3 (j = 0..3): per quad and row group 128 contiguous bytes, so the
# tile's 16-byte shared-memory loads and stores are conflict-free. Held row h of a thread is row ROWS_PER_GROUP
# row_group + (permutation ^ h), permutation = (lane_in_group >> PERMUTATION_SHIFT) & (ROWS_PER_GROUP - 1), so the row
# sums are a transposed butterfly.
QUADS = 4
QUAD_ELEMENTS = 4
ROW_GROUP_THREADS = 8
ROW_GROUPS = WARPGROUP_THREADS // ROW_GROUP_THREADS  # 16
ROWS_PER_GROUP = TILE_ROWS // ROW_GROUPS  # 4
# 8 threads = 3 bits of lane_in_group, the top 2 of them select the held-row permutation
PERMUTATION_SHIFT = 3 - (ROWS_PER_GROUP.bit_length() - 1)  # 1
NORM_OUTPUTS_PER_LANE = HEAD_DIM // WARP_THREADS  # 4
BF16_BITS = 16
BF16_HIGH_MASK = -65536

# ---------------------------------------------------------------- numerics and schedule
LOG2_E = 1.4426950408889634
RCP_FAST_LIMIT = 2.0**126
L2_NORM_EPS = 1e-6
SOFTPLUS_THRESHOLD = 20.0
CLC_RESPONSE_BYTES = 16
MAX_TOKENS = 128  # tokens the load warp's slot table holds
SLOT_TABLE_ENTRIES = MAX_TOKENS // WARP_THREADS
BA_STEP_ELEMENTS = WARP_THREADS * 8  # hidden elements per GEMV step (8 per lane)
TICKETS = MAX_TOKENS * NUM_HEADS_QK  # q / k history tickets, one per (token, qk_head)


def _ba_token_bytes(ba_input: bool, num_heads_v: int) -> int:
    """Bytes of one token's b and a (every V head, BF16) the ba-input kernel copies per (token, v_head)."""
    return 2 * num_heads_v * BF16_BYTES if ba_input else 0


@dataclass(frozen=True)
class KernelConfig:
    """The compile-time constants of one compiled kernel, passed to it as one cutlass.Constexpr argument."""

    num_heads_v: int  # V heads: 48 (Qwen3.8-27B) or 32 (Qwen3.6-35B-A3B); K heads are NUM_HEADS_QK
    d_model: int  # elements of a token's hidden vector the BA warps read; 0 in the ba-input kernel
    ba_input: bool  # True: the ba-input kernel (b and a read from ba); False: the BA-projection kernel
    conv_layout: int  # CONV_DIM_FIRST or CONV_CHANNEL_LAST
    conv_slot_stride: int  # conv pool strides in BF16 elements: per slot, per tap
    conv_tap_stride: int
    state_slot_stride: int  # SSM pool stride per slot, FP32 elements
    # the gated RMSNorm's output gate: sigmoid(z) (Qwen4) if True, else SiLU(z)
    sigmoid_gate: bool
    # ring depths: state tiles, (token, v_head) inputs, v helper operands, normalized q / k, head outputs
    state_stages: int
    input_stages: int
    operand_stages: int
    qk_stages: int
    head_stages: int
    # the store warp's bulk groups in flight before it releases a state stage
    store_groups: int
    resident_ctas: int  # CTAs resident at once (one per SM)
    static_claims: int  # claims per resident CTA taken without CLC
    # small batch sizes, the ba-input kernel only: one (token, v_head) per CTA, the state in the compute warps'
    # registers
    direct_state: bool = False
    # with direct_state: a cluster of two CTAs per (token, v_head), CTA rank r running tile r
    pair_tiles: bool = False

    @property
    def compute_warpgroups(self) -> int:
        """Two with direct state on one CTA (warpgroup w runs tile w), else one (every tile, or the CTA's tile)."""
        return 2 if self.direct_state and not self.pair_tiles else 1

    @property
    def cta_threads(self) -> int:
        if not self.ba_input:
            return CTA_THREADS
        return (
            FIRST_COMPUTE_WARP + self.compute_warpgroups * WARPS_PER_WARPGROUP
        ) * WARP_THREADS


# ---------------------------------------------------------------- numeric helpers
def _rcp_rn_fast_path(denominator):
    """The value of rcp.rn.f32 for 2^-126 <= denominator < 2^126 without its slow-path branch (one Newton step on the
    approximate reciprocal); the caller checks the range."""
    approximate = cute.math.rcp(denominator, approx=True, ftz=True)
    error = -cute.math.fma(denominator, approximate, Float32(-1.0))
    return cute.math.fma(approximate, error, approximate)


def _bf16_round(x):
    """FP32 -> BF16 (round to nearest even) -> FP32."""
    return Float32(BFloat16(x))


@dsl_user_op
def ticket_inc(address: Int64, limit: Int32, *, loc=None, ip=None) -> Int32:
    """atom.acq_rel.gpu.global.inc.u32: the old value; the counter wraps to 0 after `limit`. Inline PTX because
    CuTe DSL's atomics (cute.arch.atomic_*) have no wrapping increment."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [address.ir_value(loc=loc, ip=ip), limit.ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.inc.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# ---------------------------------------------------------------- mbarriers
class RingBarriers:
    """mbarriers of the rings, one Int64 array; regions() gives the layout and arrival counts.
    state_full / input_full: 1 (the load warp's arrive.expect_tx) + the bytes of the stage's copies;
    state_written: the compute threads; state_empty / input_empty: 1 (store warp);
    input_meta: 1 (load warp, once the stage's index is written); ba_full: the 128 BA threads (both: none in the
    ba-input kernel); input_written: the 64 helper lanes; operand_full: the v helper's 32 lanes; operand_empty: the
    compute threads and the v helper's 32 lanes after the norm; qk_full: the q/k helper's 32 lanes; qk_empty:
    the compute threads; head_full: the compute threads; head_empty: the v helper's 32 lanes; clc_full: 1 + the 16-B
    response; pair tiles only: pair_full: 1 + the peer's 4-B partial sum of squares (st.async), peer_read: rank 1's
    store warp (remote arrive, on rank 0)."""

    # __init__ sets these by name from regions(): each is the address of the region's first mbarrier
    state_full: cute.Pointer
    state_written: cute.Pointer
    state_empty: cute.Pointer
    input_full: cute.Pointer
    input_meta: cute.Pointer
    ba_full: cute.Pointer
    input_written: cute.Pointer
    input_empty: cute.Pointer
    operand_full: cute.Pointer
    operand_empty: cute.Pointer
    qk_full: cute.Pointer
    qk_empty: cute.Pointer
    head_full: cute.Pointer
    head_empty: cute.Pointer
    clc_full: cute.Pointer
    pair_full: cute.Pointer
    peer_read: cute.Pointer

    def __init__(self, barrier_array, config: KernelConfig):
        first = 0
        for name, size, _ in RingBarriers.regions(config):
            setattr(self, name, barrier_array + first)
            first += size

    @staticmethod
    def regions(config: KernelConfig):
        """(name, mbarriers, arrival count) per region, in array order."""
        c = config
        ba_stages = 0 if c.ba_input else c.input_stages
        compute_threads = c.compute_warpgroups * WARPGROUP_THREADS
        pair = 1 if c.pair_tiles else 0
        return [
            ("state_full", c.state_stages, 1),
            ("state_written", c.state_stages, WARPGROUP_THREADS),
            ("state_empty", c.state_stages, 1),
            ("input_full", c.input_stages, 1),
            ("input_meta", ba_stages, 1),
            ("ba_full", ba_stages, BA_WARPS * WARP_THREADS),
            ("input_written", c.input_stages, HELPER_THREADS),
            ("input_empty", c.input_stages, 1),
            ("operand_full", c.operand_stages, WARP_THREADS),
            ("operand_empty", c.operand_stages, compute_threads + WARP_THREADS),
            ("qk_full", c.qk_stages, WARP_THREADS),
            ("qk_empty", c.qk_stages, compute_threads),
            ("head_full", c.head_stages, compute_threads),
            ("head_empty", c.head_stages, WARP_THREADS),
            ("clc_full", 1, 1),
            ("pair_full", pair, 1),
            ("peer_read", pair, 1),
        ]

    @staticmethod
    def count(config: KernelConfig):
        return sum(size for _, size, _ in RingBarriers.regions(config))

    @staticmethod
    def init_rounds(config: KernelConfig):
        """Lane-parallel mbarrier.init: round r inits barriers 32 r + lane; per round (first index, full round,
        arrival count at the first index, [(index, new count)] where the count changes inside the round)."""
        changes: list[tuple[int, int]] = []
        first = 0
        for _, size, arrivals in RingBarriers.regions(config):
            if size > 0 and (not changes or changes[-1][1] != arrivals):
                changes.append((first, arrivals))
            first += size
        count = first
        rounds = []
        for round_first in range(0, count, WARP_THREADS):
            round_end = round_first + WARP_THREADS
            start = [a for index, a in changes if index <= round_first][-1]
            rounds.append(
                (
                    round_first,
                    round_end <= count,
                    start,
                    [
                        (index, a)
                        for index, a in changes
                        if round_first < index < round_end
                    ],
                )
            )
        return rounds


# ---------------------------------------------------------------- kernels
@cute.kernel
def cutedsl_gdn_kernel(
    qkv: cute.Tensor,  # [batch_size, conv_dim] BF16, row-strided: q | k | v before the conv (4096 + num_heads_v 128)
    z: cute.Tensor,  # [batch_size, num_heads_v * 128] BF16, row-strided: the output gate
    hidden: cute.Tensor,  # [batch_size * d_model] BF16, flat [batch_size, d_model]: the BA projection's input
    ba_weight: cute.Tensor,  # [2 num_heads_v * d_model] BF16, flat [2 num_heads_v, d_model]: b rows, then a rows
    conv_state: cute.Tensor,  # flat BF16 view of the conv pool [num_slots, conv_dim, 3] (config.conv_layout)
    conv_weight: cute.Tensor,  # [conv_dim * 4] BF16, flat [conv_dim, 4]: tap 3 multiplies the newest input
    ssm_state: cute.Tensor,  # flat FP32 view of the SSM pool [num_slots, num_heads_v, 128 head_dim_v, 128 head_dim_qk]
    indices: cute.Tensor,  # [batch_size] int32: each token's state slot in both pools; <= 0: padding token
    A_log: cute.Tensor,  # [num_heads_v] FP32 or BF16
    dt_bias: cute.Tensor,  # [num_heads_v] FP32 or BF16
    norm_weight: cute.Tensor,  # [128] FP32 or BF16: the gated RMSNorm weight
    # [1] FP32: the static FP8 scale, out = fp8(y / out_scale); None when out is BF16
    out_scale: Optional[cute.Tensor],
    # [batch_size * num_heads_v * 128], flat [batch_size, num_heads_v, 128]: BF16 y, or FP8 E4M3 fp8(y / out_scale)
    out: cute.Tensor,
    tickets: cute.Tensor,  # [TICKETS] int32: q / k history tickets per (token, qk_head), all 0 between launches
    eps: Float32,  # the gated RMSNorm epsilon
    num_tokens: Int32,  # the batch size, at most MAX_TOKENS
    # claims 0 .. token_qk_head_claims - 1 take a whole (token, qk_head) (R v heads), the rest one (token, v_head)
    token_qk_head_claims: Int32,
    config: cutlass.Constexpr,  # KernelConfig
):
    """The BA-projection kernel: b and a from hidden and ba_weight (the BA warps)."""
    _gdn_cta(
        qkv,
        z,
        hidden,
        ba_weight,
        None,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
        eps,
        num_tokens,
        token_qk_head_claims,
        config,
    )


@cute.kernel
def cutedsl_gdn_ba_input_kernel(
    qkv: cute.Tensor,  # [batch_size, conv_dim] BF16, row-strided: q | k | v before the conv (4096 + num_heads_v 128)
    z: cute.Tensor,  # [batch_size, num_heads_v * 128] BF16, row-strided: the output gate
    ba: cute.Tensor,  # [batch_size, 2 num_heads_v] BF16, row-strided: b columns, then a columns
    conv_state: cute.Tensor,  # flat BF16 view of the conv pool [num_slots, conv_dim, 3] (config.conv_layout)
    conv_weight: cute.Tensor,  # [conv_dim * 4] BF16, flat [conv_dim, 4]: tap 3 multiplies the newest input
    ssm_state: cute.Tensor,  # flat FP32 view of the SSM pool [num_slots, num_heads_v, 128 head_dim_v, 128 head_dim_qk]
    indices: cute.Tensor,  # [batch_size] int32: each token's state slot in both pools; <= 0: padding token
    A_log: cute.Tensor,  # [num_heads_v] FP32 or BF16
    dt_bias: cute.Tensor,  # [num_heads_v] FP32 or BF16
    norm_weight: cute.Tensor,  # [128] FP32 or BF16: the gated RMSNorm weight
    # [1] FP32: the static FP8 scale, out = fp8(y / out_scale); None when out is BF16
    out_scale: Optional[cute.Tensor],
    # [batch_size * num_heads_v * 128], flat [batch_size, num_heads_v, 128]: BF16 y, or FP8 E4M3 fp8(y / out_scale)
    out: cute.Tensor,
    tickets: cute.Tensor,  # [TICKETS] int32: q / k history tickets per (token, qk_head), all 0 between launches
    eps: Float32,  # the gated RMSNorm epsilon
    num_tokens: Int32,  # the batch size, at most MAX_TOKENS
    # claims 0 .. token_qk_head_claims - 1 take a whole (token, qk_head) (R v heads), the rest one (token, v_head)
    token_qk_head_claims: Int32,
    config: cutlass.Constexpr,  # KernelConfig
):
    """The ba-input kernel: b and a read from `ba` (the load warp copies the token's b and a); no BA warps."""
    _gdn_cta(
        qkv,
        z,
        None,
        None,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
        eps,
        num_tokens,
        token_qk_head_claims,
        config,
    )


@cute.jit
def _gdn_cta(
    qkv,
    z,
    hidden,
    ba_weight,
    ba,
    conv_state,
    conv_weight,
    ssm_state,
    indices,
    A_log,
    dt_bias,
    norm_weight,
    out_scale,
    out,
    tickets,
    eps,
    num_tokens,
    token_qk_head_claims,
    config: cutlass.Constexpr,
):
    """One CTA of either kernel: shared memory, mbarriers, and the warp roles."""
    num_token_v_heads = num_tokens * config.num_heads_v
    threads = config.cta_threads
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    cta, _, _ = cute.arch.block_idx()
    # pair tiles: the CTA pair (cluster) 2 u, 2 u + 1 runs claim u, CTA rank r its tile r
    rank = Int32(0)
    claim_cta = cta
    if cutlass.const_expr(config.pair_tiles):
        rank = cta % 2
        claim_cta = cta // 2

    smem = cutlass.memory.SmemAllocator()
    state_ring = smem.allocate_tensor(
        Float32,
        cute.make_layout(
            (config.state_stages, TILE_ROWS, HEAD_DIM),
            stride=(TILE_ELEMENTS, HEAD_DIM, 1),
        ),
        128,
    )
    input_qkv = smem.allocate_tensor(
        BFloat16,
        cute.make_layout(
            (config.input_stages, CHANNEL_BLOCKS, CHANNELS_PER_LANE),
            stride=(STAGE_CHANNELS, CHANNELS_PER_LANE, 1),
        ),
        128,
    )
    input_conv_state = smem.allocate_tensor(
        BFloat16,
        cute.make_layout(
            (config.input_stages, STAGE_CONV_ELEMENTS), stride=(STAGE_CONV_ELEMENTS, 1)
        ),
        128,
    )
    input_conv_weight = smem.allocate_tensor(
        BFloat16,
        cute.make_layout(
            (config.input_stages, CHANNEL_BLOCKS, CHANNELS_PER_LANE * CONV_WIDTH),
            stride=(STAGE_WEIGHT_ELEMENTS, CHANNELS_PER_LANE * CONV_WIDTH, 1),
        ),
        128,
    )
    input_z = smem.allocate_tensor(
        BFloat16,
        cute.make_layout((config.input_stages, HEAD_DIM), stride=(HEAD_DIM, 1)),
        128,
    )
    if cutlass.const_expr(config.ba_input):
        # the token's b and a from ba: [stage][b (num_heads_v), then a (num_heads_v)], BF16
        input_ba = smem.allocate_tensor(
            BFloat16,
            cute.make_layout(
                (config.input_stages, 2 * config.num_heads_v),
                stride=(2 * config.num_heads_v, 1),
            ),
            16,
        )
    else:
        # BA partials of the (token, v_head): [stage][BA warp][b, a], FP32
        input_ba = smem.allocate_tensor(
            Float32,
            cute.make_layout(
                (config.input_stages, BA_WARPS, 2), stride=(2 * BA_WARPS, 2, 1)
            ),
            16,
        )
    input_token_v_head = smem.allocate_tensor(
        Int32, cute.make_layout(config.input_stages), 16
    )
    input_slot = smem.allocate_tensor(Int32, cute.make_layout(config.input_stages), 16)
    operand_v = smem.allocate_tensor(
        BFloat16,
        cute.make_layout((config.operand_stages, HEAD_DIM), stride=(HEAD_DIM, 1)),
        16,
    )
    operand_z = smem.allocate_tensor(
        BFloat16,
        cute.make_layout((config.operand_stages, HEAD_DIM), stride=(HEAD_DIM, 1)),
        16,
    )
    operand_gates = smem.allocate_tensor(
        Float32, cute.make_layout((config.operand_stages, 2), stride=(2, 1)), 16
    )
    operand_token_v_head = smem.allocate_tensor(
        Int32, cute.make_layout(config.operand_stages), 16
    )
    operand_slot = smem.allocate_tensor(
        Int32, cute.make_layout(config.operand_stages), 16
    )
    # normalized q | k of a (token, qk_head), FP32
    qk_ring = smem.allocate_tensor(
        Float32,
        cute.make_layout(
            (config.qk_stages, 2, HEAD_DIM), stride=(2 * HEAD_DIM, HEAD_DIM, 1)
        ),
        16,
    )
    head_ring = smem.allocate_tensor(
        BFloat16,
        cute.make_layout((config.head_stages, HEAD_DIM), stride=(HEAD_DIM, 1)),
        16,
    )
    clc_response = smem.allocate_tensor(
        Int32, cute.make_layout(CLC_RESPONSE_BYTES // 4), CLC_RESPONSE_BYTES
    )
    pair_ssq = None
    if cutlass.const_expr(config.pair_tiles):
        # the peer's partial sum of squares of the head's core outputs, at index peer rank
        pair_ssq = smem.allocate_tensor(Float32, cute.make_layout(2), 16)
    barrier_array = smem.allocate_array(
        Int64, RingBarriers.count(config), byte_alignment=8
    )
    barriers = RingBarriers(barrier_array, config)

    # The load warp initializes the mbarriers; every other warp waits at named barrier 0, then runs its role. Pair
    # tiles: every thread also arrives at the cluster barrier once its CTA's mbarriers are initialized; the warps that
    # signal the peer CTA wait there first.
    if warp == LOAD_WARP:
        lane = cute.arch.lane_idx()
        slot_table = [Int32(0)] * SLOT_TABLE_ENTRIES
        for entry in cutlass.range_constexpr(SLOT_TABLE_ENTRIES):
            token = entry * WARP_THREADS + lane
            slot_table[entry] = indices[token if token < num_tokens else num_tokens - 1]
        _init_barriers(barrier_array, lane, config)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        cute.arch.barrier_arrive(barrier_id=0, number_of_threads=threads, aligned=False)
        if cutlass.const_expr(config.pair_tiles):
            cute.arch.cluster_arrive_relaxed(aligned=False)
        _load_warp(
            qkv,
            z,
            ba,
            conv_state,
            conv_weight,
            ssm_state,
            state_ring,
            input_qkv,
            input_conv_state,
            input_conv_weight,
            input_z,
            input_ba,
            input_token_v_head,
            input_slot,
            clc_response,
            barriers,
            claim_cta,
            num_token_v_heads,
            slot_table,
            config,
            token_qk_head_claims,
        )
    else:
        cute.arch.barrier(barrier_id=0, number_of_threads=threads)
        if cutlass.const_expr(config.pair_tiles):
            cute.arch.cluster_arrive_relaxed(aligned=False)
        if warp == STORE_WARP:
            _store_warp(
                conv_state,
                ssm_state,
                state_ring,
                input_conv_state,
                input_token_v_head,
                input_slot,
                tickets,
                barriers,
                config,
                token_qk_head_claims,
                rank,
            )
        elif (
            warp >= FIRST_COMPUTE_WARP + config.compute_warpgroups * WARPS_PER_WARPGROUP
        ):
            # BA warps 8-11; the ba-input kernel has none
            if cutlass.const_expr(not config.ba_input):
                _ba_warp(
                    warp - FIRST_BA_WARP,
                    hidden,
                    ba_weight,
                    input_token_v_head,
                    input_ba,
                    barriers,
                    cta,
                    token_qk_head_claims,
                    config,
                )
        elif warp == QK_HELPER_WARP:
            _qk_helper_warp(
                input_qkv,
                input_conv_state,
                input_conv_weight,
                input_token_v_head,
                qk_ring,
                barriers,
                config,
                token_qk_head_claims,
            )
        elif warp == V_HELPER_WARP:
            _v_helper_warp(
                input_qkv,
                input_z,
                input_conv_state,
                input_conv_weight,
                input_ba,
                input_token_v_head,
                input_slot,
                operand_v,
                operand_z,
                operand_gates,
                operand_token_v_head,
                operand_slot,
                head_ring,
                barriers,
                A_log,
                dt_bias,
                norm_weight,
                out_scale,
                out,
                eps,
                config,
                rank,
                pair_ssq,
            )
        elif cutlass.const_expr(config.direct_state):
            # compute warpgroup w (warps 4-7, 8-11) runs tile w; pair tiles: the CTA's one warpgroup runs tile rank
            _compute_direct(
                ssm_state,
                indices,
                operand_v,
                operand_gates,
                qk_ring,
                head_ring,
                barriers,
                claim_cta,
                rank
                if cutlass.const_expr(config.pair_tiles)
                else (warp - FIRST_COMPUTE_WARP) // WARPS_PER_WARPGROUP,
                tid % WARPGROUP_THREADS,
                config,
            )
        else:  # the compute warpgroup, warps 4-7
            _compute_warpgroup(
                state_ring,
                operand_v,
                operand_gates,
                operand_token_v_head,
                qk_ring,
                head_ring,
                barriers,
                tid % WARPGROUP_THREADS,
                config,
                token_qk_head_claims,
            )


@cute.jit
def _init_barriers(barrier_array, lane, config: cutlass.Constexpr):
    rounds = RingBarriers.init_rounds(config)
    total = RingBarriers.count(config)
    for r in cutlass.range_constexpr(len(rounds)):
        round_first, full_round, start_arrivals, changes = rounds[r]
        index = round_first + lane
        arrivals = Int32(start_arrivals)
        for c in cutlass.range_constexpr(len(changes)):
            arrivals = Int32(changes[c][1]) if index >= changes[c][0] else arrivals
        if cutlass.const_expr(full_round):
            cute.arch.mbarrier_init(barrier_array + index, arrivals)
        else:
            if index < total:
                cute.arch.mbarrier_init(barrier_array + index, arrivals)


@cute.jit
def _slot_of(slot_table, token):
    held = slot_table[0]
    for entry in cutlass.range_constexpr(1, SLOT_TABLE_ENTRIES):
        held = slot_table[entry] if token >= entry * WARP_THREADS else held
    return cute.arch.shuffle_sync(held, token % WARP_THREADS)


@cute.jit
def _token_and_head_v(token_v_head, num_heads_v: cutlass.Constexpr[int]):
    """(token, head_v) of index `token_v_head` (>= 0)."""
    token = token_v_head // num_heads_v
    return token, token_v_head - token * num_heads_v


# ---------------------------------------------------------------- load warp
@cute.jit
def _load_inputs(
    qkv,
    z,
    ba,
    conv_state,
    conv_weight,
    input_qkv,
    input_conv_state,
    input_conv_weight,
    input_z,
    input_ba,
    input_token_v_head,
    input_slot,
    barriers: RingBarriers,
    token_v_head_count,
    token_v_head,
    slot_table,
    with_qk,
    config: cutlass.Constexpr,
):
    """Load warp: the inputs of (token, v_head) `token_v_head` into input stage token_v_head_count % input_stages (the
    (token, qk_head)'s q / k channels only if with_qk; the ba-input kernel: also the token's b and a); returns the
    token's slot. The index is published (input_meta, so the BA warps start) before the slot lookup."""
    stage = token_v_head_count % config.input_stages
    cute.arch.mbarrier_wait(
        barriers.input_empty + stage,
        ((token_v_head_count // config.input_stages) % 2) ^ 1,
    )
    with cute.arch.elect_one():
        input_token_v_head[stage] = token_v_head
        if cutlass.const_expr(not config.ba_input):
            cute.arch.mbarrier_arrive(barriers.input_meta + stage)
    token, head_v = _token_and_head_v(token_v_head, config.num_heads_v)
    slot = _slot_of(slot_table, token)
    live = slot > 0
    q_channel = (head_v // (config.num_heads_v // NUM_HEADS_QK)) * HEAD_DIM
    k_channel = KEY_DIM + q_channel
    v_channel = 2 * KEY_DIM + head_v * HEAD_DIM
    with cute.arch.elect_one():
        input_slot[stage] = slot
        input_full = barriers.input_full + stage
        qk_bytes = Int32(2 * HEAD_BYTES + 2 * HEAD_WEIGHT_BYTES) + (
            Int32(2 * HEAD_CONV_BYTES) if live else 0
        )
        cute.arch.mbarrier_arrive_and_expect_tx(
            input_full,
            Int32(
                2 * HEAD_BYTES
                + HEAD_WEIGHT_BYTES
                + _ba_token_bytes(config.ba_input, config.num_heads_v)
            )
            + (Int32(HEAD_CONV_BYTES) if live else 0)
            + (qk_bytes if with_qk else 0),
        )
        token_qkv = qkv[token, None].iterator
        qkv_destination = input_qkv[stage, None, None].iterator
        weight_destination = input_conv_weight[stage, None, None].iterator
        weight_base = conv_weight.iterator
        if with_qk:
            prims.cp_async_bulk_shared_cluster_global(
                qkv_destination, token_qkv + q_channel, input_full, HEAD_BYTES
            )
            prims.cp_async_bulk_shared_cluster_global(
                qkv_destination + HEAD_DIM,
                token_qkv + k_channel,
                input_full,
                HEAD_BYTES,
            )
            prims.cp_async_bulk_shared_cluster_global(
                weight_destination,
                weight_base + q_channel * CONV_WIDTH,
                input_full,
                HEAD_WEIGHT_BYTES,
            )
            prims.cp_async_bulk_shared_cluster_global(
                weight_destination + HEAD_DIM * CONV_WIDTH,
                weight_base + k_channel * CONV_WIDTH,
                input_full,
                HEAD_WEIGHT_BYTES,
            )
        prims.cp_async_bulk_shared_cluster_global(
            qkv_destination + 2 * HEAD_DIM,
            token_qkv + v_channel,
            input_full,
            HEAD_BYTES,
        )
        prims.cp_async_bulk_shared_cluster_global(
            input_z[stage, None].iterator,
            z[token, None].iterator + head_v * HEAD_DIM,
            input_full,
            HEAD_BYTES,
        )
        if cutlass.const_expr(config.ba_input):
            prims.cp_async_bulk_shared_cluster_global(
                input_ba[stage, None].iterator,
                ba[token, None].iterator,
                input_full,
                _ba_token_bytes(config.ba_input, config.num_heads_v),
            )
        prims.cp_async_bulk_shared_cluster_global(
            weight_destination + 2 * HEAD_DIM * CONV_WIDTH,
            weight_base + v_channel * CONV_WIDTH,
            input_full,
            HEAD_WEIGHT_BYTES,
        )
        if live:
            conv_slot = conv_state.iterator + Int64(slot) * config.conv_slot_stride
            conv_destination = input_conv_state[stage, None].iterator
            if cutlass.const_expr(config.conv_layout == CONV_DIM_FIRST):
                head_elements = HEAD_DIM * CONV_STATE_LEN
                if with_qk:
                    prims.cp_async_bulk_shared_cluster_global(
                        conv_destination,
                        conv_slot + q_channel * CONV_STATE_LEN,
                        input_full,
                        HEAD_CONV_BYTES,
                    )
                    prims.cp_async_bulk_shared_cluster_global(
                        conv_destination + head_elements,
                        conv_slot + k_channel * CONV_STATE_LEN,
                        input_full,
                        HEAD_CONV_BYTES,
                    )
                prims.cp_async_bulk_shared_cluster_global(
                    conv_destination + 2 * head_elements,
                    conv_slot + v_channel * CONV_STATE_LEN,
                    input_full,
                    HEAD_CONV_BYTES,
                )
            else:
                for tap in cutlass.range_constexpr(CONV_STATE_LEN):
                    tap_source = conv_slot + tap * config.conv_tap_stride
                    tap_destination = conv_destination + tap * STAGE_CHANNELS
                    if with_qk:
                        prims.cp_async_bulk_shared_cluster_global(
                            tap_destination,
                            tap_source + q_channel,
                            input_full,
                            HEAD_BYTES,
                        )
                        prims.cp_async_bulk_shared_cluster_global(
                            tap_destination + HEAD_DIM,
                            tap_source + k_channel,
                            input_full,
                            HEAD_BYTES,
                        )
                    prims.cp_async_bulk_shared_cluster_global(
                        tap_destination + 2 * HEAD_DIM,
                        tap_source + v_channel,
                        input_full,
                        HEAD_BYTES,
                    )
    return slot


@cute.jit
def _load_state_tiles(
    ssm_state,
    state_ring,
    barriers: RingBarriers,
    token_v_head_count,
    slot,
    head_v,
    config: cutlass.Constexpr,
):
    """Load warp: the 2 state tiles of a (token, v_head), in ring order; a padding slot loads nothing (plain arrive)."""
    live = slot > 0
    head_state = (
        ssm_state.iterator
        + Int64(slot if live else 0) * config.state_slot_stride
        + head_v * HEAD_STATE_ELEMENTS
    )
    for tile in cutlass.range_constexpr(TILES_PER_HEAD):
        tile_count = token_v_head_count * TILES_PER_HEAD + tile
        stage = tile_count % config.state_stages
        cute.arch.mbarrier_wait(
            barriers.state_empty + stage, ((tile_count // config.state_stages) % 2) ^ 1
        )
        with cute.arch.elect_one():
            state_full = barriers.state_full + stage
            if live:
                cute.arch.mbarrier_arrive_and_expect_tx(state_full, TILE_BYTES)
                prims.cp_async_bulk_shared_cluster_global(
                    state_ring[stage, None, None].iterator,
                    head_state + tile * TILE_ELEMENTS,
                    state_full,
                    TILE_BYTES,
                )
            else:
                cute.arch.mbarrier_arrive(state_full)


@cute.jit
def _first_claim(
    index,
    config: cutlass.Constexpr,
):
    """The first claim of grid CTA `index` (CTAs below the resident count hold claims index, index + SMs, ..)."""
    first = index
    if cutlass.const_expr(config.static_claims > 1):
        first = (
            index
            if index < config.resident_ctas
            else index + (config.static_claims - 1) * config.resident_ctas
        )
    return first


@cute.jit
def _clc_claim(
    clc_response,
    barriers: RingBarriers,
    clc_parity,
    num_token_v_heads,
    config: cutlass.Constexpr,
):
    cute.arch.mbarrier_wait(barriers.clc_full, clc_parity)
    index, _, _, canceled = cute.arch.clc_response(clc_response.iterator)
    cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.sync_warp()
    first = _first_claim(index, config)
    return first if canceled != 0 else num_token_v_heads


@cute.jit
def _load_warp(
    qkv,
    z,
    ba,
    conv_state,
    conv_weight,
    ssm_state,
    state_ring,
    input_qkv,
    input_conv_state,
    input_conv_weight,
    input_z,
    input_ba,
    input_token_v_head,
    input_slot,
    clc_response,
    barriers: RingBarriers,
    cta,
    num_token_v_heads,
    slot_table,
    config: cutlass.Constexpr,
    token_qk_head_claims,
):
    """Load warp: per claim (claims below token_qk_head_claims: the R (token, v_head)s of one (token, qk_head), the
    q / k inputs with the first; the rest: one (token, v_head) with its q / k inputs), each (token, v_head)'s inputs
    then its 2 tiles; claims past the static ones come from CLC. Direct state: the inputs of the CTA's one
    (token, v_head) only (the compute warps load the state), no CLC."""
    heads_per_qk = config.num_heads_v // NUM_HEADS_QK
    # the first (token, v_head) of the single claims
    single_claim_start = token_qk_head_claims * heads_per_qk
    num_claims = token_qk_head_claims + (num_token_v_heads - single_claim_start)
    claim = _first_claim(cta, config)
    static_end = (
        Int32(config.static_claims * config.resident_ctas)
        if config.static_claims * config.resident_ctas < num_claims
        else num_claims
    )
    token_v_head_count = Int32(0)
    clc_parity = Int32(0)
    while claim < num_claims:
        query = claim + config.resident_ctas >= static_end
        # claims below token_qk_head_claims take a whole (token, qk_head), i.e. its R v heads; later claims take one
        # (token, v_head)
        whole_qk_head = claim < token_qk_head_claims
        first_token_v_head = (
            claim * heads_per_qk
            if whole_qk_head
            else single_claim_start + (claim - token_qk_head_claims)
        )
        for position in cutlass.range(heads_per_qk if whole_qk_head else 1):
            token_v_head = first_token_v_head + position
            slot = _load_inputs(
                qkv,
                z,
                ba,
                conv_state,
                conv_weight,
                input_qkv,
                input_conv_state,
                input_conv_weight,
                input_z,
                input_ba,
                input_token_v_head,
                input_slot,
                barriers,
                token_v_head_count,
                token_v_head,
                slot_table,
                position == 0,
                config,
            )
            if cutlass.const_expr(not config.direct_state):
                if position == 0 and query:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            barriers.clc_full, CLC_RESPONSE_BYTES
                        )
                        cute.arch.issue_clc_query(
                            barriers.clc_full, clc_response.iterator, multicast=False
                        )
                _, head_v = _token_and_head_v(token_v_head, config.num_heads_v)
                _load_state_tiles(
                    ssm_state,
                    state_ring,
                    barriers,
                    token_v_head_count,
                    slot,
                    head_v,
                    config,
                )
            token_v_head_count = token_v_head_count + 1
        next_claim = claim + config.resident_ctas
        if cutlass.const_expr(not config.direct_state):
            if query:
                next_claim = _clc_claim(
                    clc_response, barriers, clc_parity, num_claims, config
                )
                clc_parity = clc_parity ^ 1
        claim = next_claim
    # end of the CTA's (token, v_head)s: index -1 into the next input stage
    stage = token_v_head_count % config.input_stages
    cute.arch.mbarrier_wait(
        barriers.input_empty + stage,
        ((token_v_head_count // config.input_stages) % 2) ^ 1,
    )
    with cute.arch.elect_one():
        input_token_v_head[stage] = -1
        if cutlass.const_expr(not config.ba_input):
            cute.arch.mbarrier_arrive(barriers.input_meta + stage)
        cute.arch.mbarrier_arrive(barriers.input_full + stage)


# ---------------------------------------------------------------- BA warpgroup
@cute.jit
def _ba_partials(
    hidden,
    ba_weight,
    token,
    head_v,
    ba_index,
    lane,
    config: cutlass.Constexpr,
):
    """BA warp `ba_index`: the partial dot products hidden[token] . ba_weight[head_v] (b) and
    hidden[token] . ba_weight[num_heads_v + head_v] (a) over the 256-element steps ba_index, ba_index + 4, .. of d_model
    (lane `lane` takes 8 elements per step: three 16-byte global loads), FP32, reduced over the warp."""
    steps = config.d_model // BA_STEP_ELEMENTS
    row_vectors = config.d_model // 8
    partial_b = Float32(0.0)
    partial_a = Float32(0.0)
    for i in cutlass.range_constexpr((steps + BA_WARPS - 1) // BA_WARPS):
        step = i * BA_WARPS + ba_index
        if cutlass.const_expr(steps % BA_WARPS == 0):
            vector = step * WARP_THREADS + lane
            x = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            wb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            wa = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            cute.autovec_copy(
                cute.local_tile(hidden, (8,), (token * row_vectors + vector,)), x
            )
            cute.autovec_copy(
                cute.local_tile(ba_weight, (8,), (head_v * row_vectors + vector,)), wb
            )
            cute.autovec_copy(
                cute.local_tile(
                    ba_weight,
                    (8,),
                    ((config.num_heads_v + head_v) * row_vectors + vector,),
                ),
                wa,
            )
            for e in cutlass.range_constexpr(8):
                partial_b = cute.math.fma(Float32(x[e]), Float32(wb[e]), partial_b)
                partial_a = cute.math.fma(Float32(x[e]), Float32(wa[e]), partial_a)
        else:
            if step < steps:
                vector = step * WARP_THREADS + lane
                x = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                wb = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                wa = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                cute.autovec_copy(
                    cute.local_tile(hidden, (8,), (token * row_vectors + vector,)), x
                )
                cute.autovec_copy(
                    cute.local_tile(ba_weight, (8,), (head_v * row_vectors + vector,)),
                    wb,
                )
                cute.autovec_copy(
                    cute.local_tile(
                        ba_weight,
                        (8,),
                        ((config.num_heads_v + head_v) * row_vectors + vector,),
                    ),
                    wa,
                )
                for e in cutlass.range_constexpr(8):
                    partial_b = cute.math.fma(Float32(x[e]), Float32(wb[e]), partial_b)
                    partial_a = cute.math.fma(Float32(x[e]), Float32(wa[e]), partial_a)
    for offset in [16, 8, 4, 2, 1]:
        partial_b = partial_b + cute.arch.shuffle_sync_bfly(partial_b, offset=offset)
        partial_a = partial_a + cute.arch.shuffle_sync_bfly(partial_a, offset=offset)
    return partial_b, partial_a


@cute.jit
def _ba_warp(
    ba_index,
    hidden,
    ba_weight,
    input_token_v_head,
    input_ba,
    barriers: RingBarriers,
    cta,
    token_qk_head_claims,
    config: cutlass.Constexpr,
):
    """BA warp `ba_index` (0-3): per (token, v_head), its partials of b and a into the input stage; then all 128 BA
    threads arrive on ba_full (the v helper sums the 4 partials in warp order). The CTA's first (token, v_head) follows
    from the CTA index (every launched CTA that runs has one), so its dot products start without waiting for the load
    warp; later ones come from input_meta."""
    heads_per_qk = config.num_heads_v // NUM_HEADS_QK
    lane = cute.arch.lane_idx()
    token_v_head_count = Int32(0)
    claim = _first_claim(cta, config)
    token_v_head = (
        claim * heads_per_qk
        if claim < token_qk_head_claims
        else token_qk_head_claims * heads_per_qk + (claim - token_qk_head_claims)
    )
    while token_v_head >= 0:
        stage = token_v_head_count % config.input_stages
        token, head_v = _token_and_head_v(token_v_head, config.num_heads_v)
        partial_b, partial_a = _ba_partials(
            hidden, ba_weight, token, head_v, ba_index, lane, config
        )
        if lane == 0:
            input_ba[stage, ba_index, 0] = partial_b
            input_ba[stage, ba_index, 1] = partial_a
        cute.arch.mbarrier_arrive(barriers.ba_full + stage)
        token_v_head_count = token_v_head_count + 1
        stage = token_v_head_count % config.input_stages
        cute.arch.mbarrier_wait(
            barriers.input_meta + stage, (token_v_head_count // config.input_stages) % 2
        )
        token_v_head = input_token_v_head[stage]


# ---------------------------------------------------------------- store warp
@cute.jit
def _store_head_history(
    conv_state,
    input_conv_state,
    stage,
    slot,
    channel,
    source_offset: cutlass.Constexpr[int],
    config: cutlass.Constexpr,
):
    """Store warp, elected lane: the new conv history of one head's 128 channels (`channel` ..), held in the input
    stage at channel offset source_offset (updated in place by a helper), back to its slot."""
    conv_slot = conv_state.iterator + Int64(slot) * config.conv_slot_stride
    source = input_conv_state[stage, None].iterator
    if cutlass.const_expr(config.conv_layout == CONV_DIM_FIRST):
        prims.cp_async_bulk_global_shared_cta(
            conv_slot + channel * CONV_STATE_LEN,
            source + source_offset * CONV_STATE_LEN,
            HEAD_CONV_BYTES,
        )
    else:
        for tap in cutlass.range_constexpr(CONV_STATE_LEN):
            prims.cp_async_bulk_global_shared_cta(
                conv_slot + tap * config.conv_tap_stride + channel,
                source + tap * STAGE_CHANNELS + source_offset,
                HEAD_BYTES,
            )


@cute.jit
def _store_conv_history(
    conv_state,
    input_conv_state,
    barriers: RingBarriers,
    stage,
    token_v_head_count,
    token_v_head,
    slot,
    head_v,
    q_channel,
    ticket,
    single_claim_start,
    config: cutlass.Constexpr,
):
    """Store warp: once the helpers updated the (token, v_head)'s conv history in its input stage (input_written),
    bulk-store the v history and, if this (token, v_head) is its (token, qk_head)'s q / k writer, the q / k history
    (not committed)."""
    heads_per_qk = config.num_heads_v // NUM_HEADS_QK
    live = slot > 0
    cute.arch.mbarrier_wait(
        barriers.input_written + stage,
        (token_v_head_count // config.input_stages) % 2,
    )
    qk_writer = token_v_head % heads_per_qk == 0
    if token_v_head >= single_claim_start:
        qk_writer = cute.arch.shuffle_sync(ticket, 0) == heads_per_qk - 1
        if live and qk_writer:
            # the other readers' reads of the q / k history precede their tickets, which precede ours
            cute.arch.fence_proxy("async.global")
    with cute.arch.elect_one():
        if live:
            _store_head_history(
                conv_state,
                input_conv_state,
                stage,
                slot,
                2 * KEY_DIM + head_v * HEAD_DIM,
                2 * HEAD_DIM,
                config,
            )
            if qk_writer:
                _store_head_history(
                    conv_state,
                    input_conv_state,
                    stage,
                    slot,
                    q_channel,
                    0,
                    config,
                )
                _store_head_history(
                    conv_state,
                    input_conv_state,
                    stage,
                    slot,
                    KEY_DIM + q_channel,
                    HEAD_DIM,
                    config,
                )


@cute.jit
def _store_warp(
    conv_state,
    ssm_state,
    state_ring,
    input_conv_state,
    input_token_v_head,
    input_slot,
    tickets,
    barriers: RingBarriers,
    config: cutlass.Constexpr,
    token_qk_head_claims,
    rank,
):
    """Store warp: per tile in ring order, wait state_written, bulk-store the tile (its own bulk group), then release
    the stage store_groups groups later once its store has read shared memory; a (token, v_head)'s first bulk group
    also holds its new conv history, and its release frees the (token, v_head)'s input stage. Padding slots store
    nothing. Direct state: the conv history only (the compute warps store the state); pair tiles: rank 0 stores it
    once rank 1's copy of it landed (peer_read), rank 1 nothing.

    The new q / k history: the first (token, v_head) of a whole (token, qk_head) claim writes it (the CTA is the only
    reader). The R (token, v_head)s of a (token, qk_head) taken one per claim are R readers (a CTA pair is one),
    ordered by a ticket per (token, qk_head) that lane 0 takes once the (token, v_head)'s inputs landed (input_full,
    so this CTA's read of the history is done); the one that gets R - 1 is the last reader and writes it."""
    heads_per_qk = config.num_heads_v // NUM_HEADS_QK
    single_claim_start = token_qk_head_claims * heads_per_qk
    lane = cute.arch.lane_idx()
    token_v_head_count = Int32(0)
    cute.arch.mbarrier_wait(barriers.input_full, 0)
    token_v_head = input_token_v_head[0]
    slot = input_slot[0]
    while token_v_head >= 0:
        stage = token_v_head_count % config.input_stages
        token, head_v = _token_and_head_v(token_v_head, config.num_heads_v)
        q_channel = (head_v // heads_per_qk) * HEAD_DIM
        live = slot > 0
        ticket = Int32(0)
        if cutlass.const_expr(config.pair_tiles):
            if rank == 0:
                # phase 0: a CTA pair runs exactly one (token, v_head) (the host takes pair tiles only then)
                cute.arch.mbarrier_wait(barriers.peer_read, 0)
                if token_v_head >= single_claim_start and live and lane == 0:
                    ticket = ticket_inc(
                        get_ptr_as_int64(
                            tickets, token * NUM_HEADS_QK + head_v // heads_per_qk
                        ),
                        Int32(heads_per_qk - 1),
                    )
                # rank 1's reads of the history precede its arrive
                cute.arch.fence_proxy("async.global")
                _store_conv_history(
                    conv_state,
                    input_conv_state,
                    barriers,
                    stage,
                    token_v_head_count,
                    token_v_head,
                    slot,
                    head_v,
                    q_channel,
                    ticket,
                    single_claim_start,
                    config,
                )
            else:
                cute.arch.cluster_wait()  # rank 0's mbarriers are initialized
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(
                        barriers.peer_read, 0, scope=_nvvm.MemScopeKind.CLUSTER
                    )
        else:
            if token_v_head >= single_claim_start and live and lane == 0:
                ticket = ticket_inc(
                    get_ptr_as_int64(
                        tickets, token * NUM_HEADS_QK + head_v // heads_per_qk
                    ),
                    Int32(heads_per_qk - 1),
                )
        if cutlass.const_expr(config.direct_state):
            if cutlass.const_expr(not config.pair_tiles):
                _store_conv_history(
                    conv_state,
                    input_conv_state,
                    barriers,
                    stage,
                    token_v_head_count,
                    token_v_head,
                    slot,
                    head_v,
                    q_channel,
                    ticket,
                    single_claim_start,
                    config,
                )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(barriers.input_empty + stage)
        else:
            head_state = (
                ssm_state.iterator
                + Int64(slot if live else 0) * config.state_slot_stride
                + head_v * HEAD_STATE_ELEMENTS
            )
            for tile in cutlass.range_constexpr(TILES_PER_HEAD):
                tile_count = token_v_head_count * TILES_PER_HEAD + tile
                state_stage = tile_count % config.state_stages
                cute.arch.mbarrier_wait(
                    barriers.state_written + state_stage,
                    (tile_count // config.state_stages) % 2,
                )
                if cutlass.const_expr(tile == 0):
                    _store_conv_history(
                        conv_state,
                        input_conv_state,
                        barriers,
                        stage,
                        token_v_head_count,
                        token_v_head,
                        slot,
                        head_v,
                        q_channel,
                        ticket,
                        single_claim_start,
                        config,
                    )
                if live:
                    with cute.arch.elect_one():
                        prims.cp_async_bulk_global_shared_cta(
                            head_state + tile * TILE_ELEMENTS,
                            state_ring[state_stage, None, None].iterator,
                            TILE_BYTES,
                        )
                cute.arch.cp_async_bulk_commit_group()
                if tile_count >= config.store_groups:
                    cute.arch.cp_async_bulk_wait_group(config.store_groups, read=True)
                    released = tile_count - config.store_groups
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(
                            barriers.state_empty + (released % config.state_stages)
                        )
                        if released % TILES_PER_HEAD == 0:
                            cute.arch.mbarrier_arrive(
                                barriers.input_empty
                                + ((released // TILES_PER_HEAD) % config.input_stages)
                            )
        token_v_head_count = token_v_head_count + 1
        stage = token_v_head_count % config.input_stages
        cute.arch.mbarrier_wait(
            barriers.input_full + stage, (token_v_head_count // config.input_stages) % 2
        )
        token_v_head = input_token_v_head[stage]
        slot = input_slot[stage]
    cute.arch.cp_async_bulk_wait_group(0, read=True)


# ---------------------------------------------------------------- helpers: conv, gates, norm
@cute.jit
def _unpack_bf16_words(words, values):
    for word in cutlass.range_constexpr(cute.size(words)):
        bits = words[word]
        values[2 * word] = (bits << BF16_BITS).bitcast(Float32)
        values[2 * word + 1] = (bits & Int32(BF16_HIGH_MASK)).bitcast(Float32)


@cute.jit
def _load_coefficients(block_coefficients, block):
    """The 32 BF16 conv coefficients of channel block `block` (64 B, 4 chunks of 16 B), as 16 words in chunk order;
    lane-swizzled chunk order so the 8 lanes of a quarter-warp hit 8 different 16-B bank groups."""
    words = cute.recast_tensor(block_coefficients, Int32)
    swizzle = (block >> 1) & (CONV_WIDTH - 1)
    loaded = cute.make_rmem_tensor(cute.make_layout((4, CONV_WIDTH)), Int32)
    for step in cutlass.range_constexpr(CONV_WIDTH):
        cute.autovec_copy(
            cute.local_tile(words, (4,), (swizzle ^ step,)), loaded[None, step]
        )
    swap_odd = (swizzle & 1) != 0
    swap_pairs = (swizzle & 2) != 0
    partial = cute.make_rmem_tensor(cute.make_layout((4, CONV_WIDTH)), Int32)
    ordered = cute.make_rmem_tensor(cute.make_layout(4 * CONV_WIDTH), Int32)
    for chunk in cutlass.range_constexpr(CONV_WIDTH):
        for word in cutlass.range_constexpr(4):
            partial[word, chunk] = (
                loaded[word, chunk ^ 1] if swap_odd else loaded[word, chunk]
            )
    for chunk in cutlass.range_constexpr(CONV_WIDTH):
        for word in cutlass.range_constexpr(4):
            ordered[chunk * 4 + word] = (
                partial[word, chunk ^ 2] if swap_pairs else partial[word, chunk]
            )
    return ordered


@cute.jit
def _conv_block(
    input_qkv,
    input_conv_state,
    input_conv_weight,
    stage,
    block,
    conv_layout: cutlass.Constexpr[int],
):
    """Helper lane: causal conv1d + SiLU of channel block `block` of the stage. Window [state 0, 1, 2, input]; each
    tap product rounded to BF16, the 4 summed in FP32 in tap order; SiLU = sum / (1 + 2^(-sum log2 e)) with
    ex2.approx and rcp.rn; result rounded to BF16. Writes the new conv state [state 1, 2, input] back in place."""
    inputs = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), BFloat16)
    cute.autovec_copy(input_qkv[stage, block, None], inputs)
    stage_conv = input_conv_state[stage, None]
    old_state = cute.make_rmem_tensor(
        cute.make_layout(CHANNELS_PER_LANE * CONV_STATE_LEN), BFloat16
    )
    if cutlass.const_expr(conv_layout == CONV_DIM_FIRST):
        cute.autovec_copy(
            cute.local_tile(
                stage_conv, (CHANNELS_PER_LANE * CONV_STATE_LEN,), (block,)
            ),
            old_state,
        )
    else:
        for tap in cutlass.range_constexpr(CONV_STATE_LEN):
            tap_values = cute.make_rmem_tensor(
                cute.make_layout(CHANNELS_PER_LANE), BFloat16
            )
            cute.autovec_copy(
                cute.local_tile(
                    stage_conv, (CHANNELS_PER_LANE,), (tap * CHANNEL_BLOCKS + block,)
                ),
                tap_values,
            )
            for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
                old_state[channel * CONV_STATE_LEN + tap] = tap_values[channel]
    coefficients = cute.recast_tensor(
        _load_coefficients(input_conv_weight[stage, block, None], block), BFloat16
    )
    conv_sum = [Float32(0.0)] * CHANNELS_PER_LANE
    denominator = [Float32(0.0)] * CHANNELS_PER_LANE
    reciprocal = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), Float32)
    out_of_range = Int32(0)
    for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
        channel_sum = _bf16_round(
            Float32(coefficients[channel * CONV_WIDTH])
            * Float32(old_state[channel * CONV_STATE_LEN])
        )
        for position in cutlass.range_constexpr(1, CONV_STATE_LEN):
            channel_sum = channel_sum + _bf16_round(
                Float32(coefficients[channel * CONV_WIDTH + position])
                * Float32(old_state[channel * CONV_STATE_LEN + position])
            )
        channel_sum = channel_sum + _bf16_round(
            Float32(coefficients[channel * CONV_WIDTH + CONV_STATE_LEN])
            * Float32(inputs[channel])
        )
        conv_sum[channel] = channel_sum
        denominator[channel] = Float32(1.0) + cute.math.exp2(
            -channel_sum * Float32(LOG2_E), approx=True, ftz=True
        )
        reciprocal[channel] = _rcp_rn_fast_path(denominator[channel])
        out_of_range = (
            out_of_range if denominator[channel] < Float32(RCP_FAST_LIMIT) else Int32(1)
        )
    if out_of_range != 0:
        for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
            reciprocal[channel] = cute.math.rcp(denominator[channel])
    silu = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), Float32)
    new_state = cute.make_rmem_tensor(
        cute.make_layout(CHANNELS_PER_LANE * CONV_STATE_LEN), BFloat16
    )
    for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
        silu[channel] = conv_sum[channel] * reciprocal[channel]
        new_state[channel * CONV_STATE_LEN] = old_state[channel * CONV_STATE_LEN + 1]
        new_state[channel * CONV_STATE_LEN + 1] = old_state[
            channel * CONV_STATE_LEN + 2
        ]
        new_state[channel * CONV_STATE_LEN + 2] = inputs[channel]
    if cutlass.const_expr(conv_layout == CONV_DIM_FIRST):
        cute.autovec_copy(
            new_state,
            cute.local_tile(
                stage_conv, (CHANNELS_PER_LANE * CONV_STATE_LEN,), (block,)
            ),
        )
    else:
        for tap in cutlass.range_constexpr(CONV_STATE_LEN):
            tap_values = cute.make_rmem_tensor(
                cute.make_layout(CHANNELS_PER_LANE), BFloat16
            )
            for channel in cutlass.range_constexpr(CHANNELS_PER_LANE):
                tap_values[channel] = new_state[channel * CONV_STATE_LEN + tap]
            cute.autovec_copy(
                tap_values,
                cute.local_tile(
                    stage_conv, (CHANNELS_PER_LANE,), (tap * CHANNEL_BLOCKS + block,)
                ),
            )
    conv_out = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), BFloat16)
    conv_out.store(silu.load().to(BFloat16))
    return conv_out


@cute.jit
def _gates(a, b, A_log, dt_bias):
    """alpha = exp(-exp(A_log) softplus(a + dt_bias)) (softplus threshold 20), beta = sigmoid(b)."""
    dt = a + dt_bias
    softplus_value = cute.math.log2(
        Float32(1.0) + cute.math.exp2(dt * Float32(LOG2_E), approx=True, ftz=True),
        approx=True,
        ftz=True,
    ) * Float32(1.0 / LOG2_E)
    softplus_dt = softplus_value if dt <= Float32(SOFTPLUS_THRESHOLD) else dt
    decay = cute.math.exp2(A_log * Float32(LOG2_E), approx=True, ftz=True)
    alpha = cute.math.exp2(
        -decay * softplus_dt * Float32(LOG2_E), approx=True, ftz=True
    )
    beta = cute.math.div(
        Float32(1.0),
        Float32(1.0) + cute.math.exp2(-b * Float32(LOG2_E), approx=True, ftz=True),
        full=True,
    )
    return alpha, beta


@cute.jit
def _gated_norm(
    gdn_out,
    head_z,
    norm_weights,
    out,
    token_v_head,
    lane,
    eps,
    scale_reciprocal,
    live,
    sigmoid_gate: cutlass.Constexpr[bool],
    barriers: RingBarriers,
    pair_ssq,
    rank,
    pair_tiles: cutlass.Constexpr[bool],
):
    """Helper warp: gated RMSNorm of one V head's 128 BF16 core outputs (lane: 4 of them), y = bf16(core inv_rms w
    gate) with gate = sigmoid(z) or SiLU(z) (zero for padding); out is BF16 (y, one 8-B store per lane) or FP8 E4M3
    (y times scale_reciprocal with saturation, one 4-B store per lane). Pair tiles: this CTA holds the outputs of its
    tile only (lanes 16 rank .. 16 rank + 15); the two partial sums of squares are exchanged and added in rank order,
    and each CTA stores its lanes' outputs."""
    words_per_lane = NORM_OUTPUTS_PER_LANE // 2
    core_words = cute.make_rmem_tensor(cute.make_layout(words_per_lane), Int32)
    z_words = cute.make_rmem_tensor(cute.make_layout(words_per_lane), Int32)
    cute.autovec_copy(
        cute.local_tile(cute.recast_tensor(gdn_out, Int32), (words_per_lane,), (lane,)),
        core_words,
    )
    cute.autovec_copy(
        cute.local_tile(cute.recast_tensor(head_z, Int32), (words_per_lane,), (lane,)),
        z_words,
    )
    values = cute.make_rmem_tensor(cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32)
    z_values = cute.make_rmem_tensor(cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32)
    _unpack_bf16_words(core_words, values)
    _unpack_bf16_words(z_words, z_values)
    sum_of_squares = cute.math.fma(values[0], values[0], values[1] * values[1])
    for element in cutlass.range_constexpr(2, NORM_OUTPUTS_PER_LANE):
        sum_of_squares = cute.math.fma(values[element], values[element], sum_of_squares)
    if cutlass.const_expr(pair_tiles):
        # this CTA holds the outputs of its tile: lanes 16 rank .. 16 rank + 15
        own = (lane // (WARP_THREADS // 2)) == rank
        sum_of_squares = sum_of_squares if own else Float32(0.0)
    for offset in [16, 8, 4, 2, 1]:
        sum_of_squares = sum_of_squares + cute.arch.shuffle_sync_bfly(
            sum_of_squares, offset=offset
        )
    if cutlass.const_expr(pair_tiles):
        # the partial sum to the peer (st.async into its pair_ssq[rank], completing its pair_full)
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(barriers.pair_full, FP32_BYTES)
            cute.arch.store_async_dsmem(
                pair_ssq.iterator + rank,
                sum_of_squares.bitcast(Int32),
                barriers.pair_full,
                1 - rank,
            )
        # phase 0: a CTA pair runs exactly one (token, v_head)
        cute.arch.mbarrier_wait(barriers.pair_full, 0)
        peer_sum = pair_ssq[1 - rank]
        # rank order, so both CTAs get the same sum
        sum_of_squares = (
            sum_of_squares + peer_sum if rank == 0 else peer_sum + sum_of_squares
        )
    # / 128 is exact (a power of two)
    inverse_rms = cute.math.rsqrt(
        sum_of_squares * Float32(1.0 / HEAD_DIM) + eps, approx=True, ftz=True
    )
    normalized = cute.make_rmem_tensor(cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32)
    for element in cutlass.range_constexpr(NORM_OUTPUTS_PER_LANE):
        z_value = z_values[element]
        gate = cute.math.div(
            Float32(1.0),
            cute.math.exp2(z_value * Float32(-LOG2_E), approx=True, ftz=True)
            + Float32(1.0),
            full=True,
        )
        if cutlass.const_expr(not sigmoid_gate):
            gate = gate * z_value
        value = inverse_rms * values[element] * Float32(norm_weights[element]) * gate
        normalized[element] = value if live else Float32(0.0)
    normalized_bf16 = cute.make_rmem_tensor(
        cute.make_layout(NORM_OUTPUTS_PER_LANE), BFloat16
    )
    normalized_bf16.store(normalized.load().to(BFloat16))
    if cutlass.const_expr(out.element_type == BFloat16):
        vector = token_v_head * WARP_THREADS + lane
        if cutlass.const_expr(pair_tiles):
            if own:
                cute.autovec_copy(
                    normalized_bf16,
                    cute.local_tile(out, (NORM_OUTPUTS_PER_LANE,), (vector,)),
                )
        else:
            cute.autovec_copy(
                normalized_bf16,
                cute.local_tile(out, (NORM_OUTPUTS_PER_LANE,), (vector,)),
            )
    else:
        rounded = cute.make_rmem_tensor(
            cute.make_layout(NORM_OUTPUTS_PER_LANE), Float32
        )
        _unpack_bf16_words(cute.recast_tensor(normalized_bf16, Int32), rounded)
        out_fp8 = cute.make_rmem_tensor(
            cute.make_layout(NORM_OUTPUTS_PER_LANE), out.element_type
        )
        out_fp8.store((rounded.load() * scale_reciprocal).to(out.element_type))
        vector = token_v_head * WARP_THREADS + lane
        if cutlass.const_expr(pair_tiles):
            if own:
                cute.autovec_copy(
                    out_fp8, cute.local_tile(out, (NORM_OUTPUTS_PER_LANE,), (vector,))
                )
        else:
            cute.autovec_copy(
                out_fp8, cute.local_tile(out, (NORM_OUTPUTS_PER_LANE,), (vector,))
            )


@cute.jit
def _qk_helper_warp(
    input_qkv,
    input_conv_state,
    input_conv_weight,
    input_token_v_head,
    qk_ring,
    barriers: RingBarriers,
    config: cutlass.Constexpr,
    token_qk_head_claims,
):
    """q/k helper (warp 1), per (token, v_head) that starts a (token, qk_head) in this CTA (the first of a whole
    (token, qk_head) claim, every single claim): conv + SiLU of the (token, qk_head)'s q (lanes 0-15) and k (lanes
    16-31) channels (new history written back in place), L2 norm (q also times 1/sqrt(128)) into the q/k ring."""
    heads_per_qk = config.num_heads_v // NUM_HEADS_QK
    single_claim_start = token_qk_head_claims * heads_per_qk
    lane = cute.arch.lane_idx()
    token_v_head_count = Int32(0)
    token_qk_head_count = Int32(0)
    cute.arch.mbarrier_wait(barriers.input_full, 0)
    token_v_head = input_token_v_head[0]
    while token_v_head >= 0:
        stage = token_v_head_count % config.input_stages
        if token_v_head < single_claim_start and token_v_head % heads_per_qk != 0:
            cute.arch.mbarrier_arrive(barriers.input_written + stage)
        else:
            qk_stage = token_qk_head_count % config.qk_stages
            cute.arch.mbarrier_wait(
                barriers.qk_empty + qk_stage,
                ((token_qk_head_count // config.qk_stages) % 2) ^ 1,
            )
            conv_out = _conv_block(
                input_qkv,
                input_conv_state,
                input_conv_weight,
                stage,
                lane,
                config.conv_layout,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(barriers.input_written + stage)
            _qk_normalize(conv_out, qk_ring, qk_stage, lane)
            cute.arch.mbarrier_arrive(barriers.qk_full + qk_stage)
            token_qk_head_count = token_qk_head_count + 1
        token_v_head_count = token_v_head_count + 1
        stage = token_v_head_count % config.input_stages
        cute.arch.mbarrier_wait(
            barriers.input_full + stage, (token_v_head_count // config.input_stages) % 2
        )
        token_v_head = input_token_v_head[stage]


@cute.jit
def _qk_normalize(conv_out, qk_ring, qk_stage, lane):
    """q/k helper: L2 norm of the lane's 8 conv outputs over its 16-lane half (q: lanes 0-15, also times
    1/sqrt(128); k: lanes 16-31) into the q/k ring."""
    values = cute.make_rmem_tensor(cute.make_layout(CHANNELS_PER_LANE), Float32)
    _unpack_bf16_words(cute.recast_tensor(conv_out, Int32), values)
    sum_of_squares = Float32(0.0)
    for element in cutlass.range_constexpr(CHANNELS_PER_LANE):
        sum_of_squares += values[element] * values[element]
    for offset in [8, 4, 2, 1]:
        sum_of_squares += cute.arch.shuffle_sync_bfly(sum_of_squares, offset=offset)
    inverse_norm = cute.math.rsqrt(
        sum_of_squares + Float32(L2_NORM_EPS), approx=True, ftz=True
    )
    if lane < 16:
        inverse_norm = inverse_norm * Float32(HEAD_DIM**-0.5)
    for element in cutlass.range_constexpr(CHANNELS_PER_LANE):
        values[element] = values[element] * inverse_norm
    cute.autovec_copy(
        values,
        cute.local_tile(
            qk_ring[qk_stage, lane // 16, None], (CHANNELS_PER_LANE,), (lane % 16,)
        ),
    )


@cute.jit
def _norm_token_v_head(
    token_v_head_count,
    head_ring,
    operand_z,
    operand_token_v_head,
    operand_slot,
    barriers: RingBarriers,
    norm_weights,
    out,
    lane,
    eps,
    scale,
    config: cutlass.Constexpr,
    rank,
    pair_ssq,
):
    """v helper: the gated RMSNorm (+ FP8 with the scale; scale is None for a BF16 out) of the
    token_v_head_count-th (token, v_head), whose 128 core outputs the compute warpgroup(s) put in the head ring."""
    head_stage = token_v_head_count % config.head_stages
    operand_stage = token_v_head_count % config.operand_stages
    cute.arch.mbarrier_wait(
        barriers.head_full + head_stage, (token_v_head_count // config.head_stages) % 2
    )
    token_v_head = operand_token_v_head[operand_stage]
    slot = operand_slot[operand_stage]
    _gated_norm(
        head_ring[head_stage, None],
        operand_z[operand_stage, None],
        norm_weights,
        out,
        token_v_head,
        lane,
        eps,
        cute.math.rcp(Float32(scale))
        if cutlass.const_expr(scale is not None)
        else None,
        slot > 0,
        config.sigmoid_gate,
        barriers,
        pair_ssq,
        rank,
        config.pair_tiles,
    )
    cute.arch.mbarrier_arrive(barriers.head_empty + head_stage)
    cute.arch.mbarrier_arrive(barriers.operand_empty + operand_stage)


@cute.jit
def _v_helper_warp(
    input_qkv,
    input_z,
    input_conv_state,
    input_conv_weight,
    input_ba,
    input_token_v_head,
    input_slot,
    operand_v,
    operand_z,
    operand_gates,
    operand_token_v_head,
    operand_slot,
    head_ring,
    barriers: RingBarriers,
    A_log,
    dt_bias,
    norm_weight,
    out_scale,
    out,
    eps,
    config: cutlass.Constexpr,
    rank,
    pair_ssq,
):
    """v helper (warp 3), per (token, v_head): conv + SiLU of the head's v (lanes 0-15, 8 channels each), z, and the
    gates from the BA partials (the ba-input kernel: from the token's b and a in the input stage) into the operand ring;
    then the gated RMSNorm (+ FP8) of the previous (token, v_head)."""
    lane = cute.arch.lane_idx()
    if cutlass.const_expr(config.pair_tiles):
        cute.arch.cluster_wait()  # the peer's mbarriers are initialized before the norm's exchange
    # the parameters are loaded here and converted where they are used: a conversion here would wait for the cold
    # loads before the first (token, v_head)'s v conv
    norm_weights = [
        norm_weight[NORM_OUTPUTS_PER_LANE * lane + e]
        for e in range(NORM_OUTPUTS_PER_LANE)
    ]
    scale = out_scale[0] if cutlass.const_expr(out_scale is not None) else None
    # lane holds A_log / dt_bias of V heads lane and lane + 32
    lane_A_log = [A_log[lane]]
    lane_dt_bias = [dt_bias[lane]]
    if cutlass.const_expr(config.num_heads_v > WARP_THREADS):
        upper = (
            lane + WARP_THREADS
            if lane + WARP_THREADS < config.num_heads_v
            else config.num_heads_v - 1
        )
        lane_A_log.append(A_log[upper])
        lane_dt_bias.append(dt_bias[upper])
    token_v_head_count = Int32(0)
    cute.arch.mbarrier_wait(barriers.input_full, 0)
    token_v_head = input_token_v_head[0]
    while token_v_head >= 0:
        stage = token_v_head_count % config.input_stages
        input_parity = (token_v_head_count // config.input_stages) % 2
        slot = input_slot[stage]
        operand_stage = token_v_head_count % config.operand_stages
        cute.arch.mbarrier_wait(
            barriers.operand_empty + operand_stage,
            ((token_v_head_count // config.operand_stages) % 2) ^ 1,
        )
        if lane < V_BLOCKS:
            conv_out = _conv_block(
                input_qkv,
                input_conv_state,
                input_conv_weight,
                stage,
                V_FIRST_BLOCK + lane,
                config.conv_layout,
            )
            cute.autovec_copy(
                conv_out,
                cute.local_tile(
                    operand_v[operand_stage, None], (CHANNELS_PER_LANE,), (lane,)
                ),
            )
            z_values = cute.make_rmem_tensor(
                cute.make_layout(CHANNELS_PER_LANE), BFloat16
            )
            cute.autovec_copy(
                cute.local_tile(input_z[stage, None], (CHANNELS_PER_LANE,), (lane,)),
                z_values,
            )
            cute.autovec_copy(
                z_values,
                cute.local_tile(
                    operand_z[operand_stage, None], (CHANNELS_PER_LANE,), (lane,)
                ),
            )
        _, head_v = _token_and_head_v(token_v_head, config.num_heads_v)
        head_A_log = cute.arch.shuffle_sync(
            Float32(lane_A_log[0]), head_v % WARP_THREADS
        )
        head_dt_bias = cute.arch.shuffle_sync(
            Float32(lane_dt_bias[0]), head_v % WARP_THREADS
        )
        if cutlass.const_expr(config.num_heads_v > WARP_THREADS):
            upper_A_log = cute.arch.shuffle_sync(
                Float32(lane_A_log[1]), head_v % WARP_THREADS
            )
            upper_dt_bias = cute.arch.shuffle_sync(
                Float32(lane_dt_bias[1]), head_v % WARP_THREADS
            )
            head_A_log = upper_A_log if head_v >= WARP_THREADS else head_A_log
            head_dt_bias = upper_dt_bias if head_v >= WARP_THREADS else head_dt_bias
        if cutlass.const_expr(config.ba_input):
            a_value = Float32(input_ba[stage, config.num_heads_v + head_v])
            b_value = Float32(input_ba[stage, head_v])
        else:
            cute.arch.mbarrier_wait(barriers.ba_full + stage, input_parity)
            b_sum = input_ba[stage, 0, 0]
            a_sum = input_ba[stage, 0, 1]
            for warp in cutlass.range_constexpr(1, BA_WARPS):
                b_sum = b_sum + input_ba[stage, warp, 0]
                a_sum = a_sum + input_ba[stage, warp, 1]
            a_value = _bf16_round(a_sum)
            b_value = _bf16_round(b_sum)
        alpha, beta = _gates(a_value, b_value, head_A_log, head_dt_bias)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.mbarrier_arrive(barriers.input_written + stage)
        if lane == 0:
            operand_gates[operand_stage, 0] = alpha
            operand_gates[operand_stage, 1] = beta
            operand_token_v_head[operand_stage] = token_v_head
            operand_slot[operand_stage] = slot
        cute.arch.mbarrier_arrive(barriers.operand_full + operand_stage)
        if token_v_head_count > 0:
            _norm_token_v_head(
                token_v_head_count - 1,
                head_ring,
                operand_z,
                operand_token_v_head,
                operand_slot,
                barriers,
                norm_weights,
                out,
                lane,
                eps,
                scale,
                config,
                rank,
                pair_ssq,
            )
        token_v_head_count = token_v_head_count + 1
        stage = token_v_head_count % config.input_stages
        cute.arch.mbarrier_wait(
            barriers.input_full + stage, (token_v_head_count // config.input_stages) % 2
        )
        token_v_head = input_token_v_head[stage]
    # end: index -1 to the compute warpgroup, then the norm of the last (token, v_head)
    operand_stage = token_v_head_count % config.operand_stages
    cute.arch.mbarrier_wait(
        barriers.operand_empty + operand_stage,
        ((token_v_head_count // config.operand_stages) % 2) ^ 1,
    )
    if lane == 0:
        operand_token_v_head[operand_stage] = -1
    cute.arch.mbarrier_arrive(barriers.operand_full + operand_stage)
    if token_v_head_count > 0:
        _norm_token_v_head(
            token_v_head_count - 1,
            head_ring,
            operand_z,
            operand_token_v_head,
            operand_slot,
            barriers,
            norm_weights,
            out,
            lane,
            eps,
            scale,
            config,
            rank,
            pair_ssq,
        )


# ---------------------------------------------------------------- compute warpgroup
@cute.jit
def _load_quads(vector, lane_in_group):
    """The thread's 4 quads (head_dim_qk 32 j + 4 lane_in_group .. + 3) of a 128-entry FP32 vector: four 16-B loads."""
    quads = cute.make_rmem_tensor(
        cute.make_layout((QUADS, QUAD_ELEMENTS), stride=(QUAD_ELEMENTS, 1)), Float32
    )
    for quad in cutlass.range_constexpr(QUADS):
        cute.autovec_copy(
            cute.local_tile(
                vector, (QUAD_ELEMENTS,), (quad * ROW_GROUP_THREADS + lane_in_group,)
            ),
            quads[quad, None],
        )
    return quads


def _row_group_sum(partials):  # plain Python: the loops below unroll while tracing
    """Full row sums of the row group's rows from partials[held_row][half] (transposed butterfly over the 8 threads);
    returns the sum of held row 0."""
    sums = [
        partials[held_row][0] + partials[held_row][1]
        for held_row in range(len(partials))
    ]
    offset = ROW_GROUP_THREADS // 2
    # the partner at `offset` holds the rows with that permutation bit flipped
    while len(sums) > 1:
        half = len(sums) // 2
        sums = [
            sums[h] + cute.arch.shuffle_sync_bfly(sums[h + half], offset=offset)
            for h in range(half)
        ]
        offset //= 2
    total = sums[0]
    while offset >= 1:  # the partners left hold the same row, other quads
        total = total + cute.arch.shuffle_sync_bfly(total, offset=offset)
        offset //= 2
    return total


def _new_tile_state():
    """[held row][quad][4]: the 4 held rows of one head_dim_qk adjacent (packed FMAs pair held rows 0, 1 and 2, 3)."""
    return cute.make_rmem_tensor(
        cute.make_layout(
            (ROWS_PER_GROUP, QUADS, QUAD_ELEMENTS),
            stride=(1, QUAD_ELEMENTS * ROWS_PER_GROUP, ROWS_PER_GROUP),
        ),
        Float32,
    )


def _tile_rows(row_group, row_permutation):  # plain Python
    """The tile rows of the thread's held rows 0..3: 4 row_group + (row_permutation ^ held_row)."""
    held_rows = [ROWS_PER_GROUP * row_group + row_permutation]
    for held_row in range(1, ROWS_PER_GROUP):
        held_rows.append(ROWS_PER_GROUP * row_group + (row_permutation ^ held_row))
    return held_rows


@cute.jit
def _load_tile(tile, state, tile_rows, lane_in_group):
    """The thread's 4 rows x 4 quads of an FP32 tile [64, 128] (shared or global memory) into `state`."""
    for held_row in cutlass.range_constexpr(ROWS_PER_GROUP):
        for quad in cutlass.range_constexpr(QUADS):
            loaded = cute.make_rmem_tensor(cute.make_layout(QUAD_ELEMENTS), Float32)
            cute.autovec_copy(
                cute.local_tile(
                    tile[tile_rows[held_row], None],
                    (QUAD_ELEMENTS,),
                    (quad * ROW_GROUP_THREADS + lane_in_group,),
                ),
                loaded,
            )
            for element in cutlass.range_constexpr(QUAD_ELEMENTS):
                state[held_row, quad, element] = loaded[element]


@cute.jit
def _store_tile(tile, state, tile_rows, lane_in_group):
    """`state` back to the thread's 4 rows x 4 quads of an FP32 tile [64, 128] (shared or global memory)."""
    for held_row in cutlass.range_constexpr(ROWS_PER_GROUP):
        for quad in cutlass.range_constexpr(QUADS):
            stored = cute.make_rmem_tensor(cute.make_layout(QUAD_ELEMENTS), Float32)
            for element in cutlass.range_constexpr(QUAD_ELEMENTS):
                stored[element] = state[held_row, quad, element]
            cute.autovec_copy(
                stored,
                cute.local_tile(
                    tile[tile_rows[held_row], None],
                    (QUAD_ELEMENTS,),
                    (quad * ROW_GROUP_THREADS + lane_in_group,),
                ),
            )


@cute.jit
def _delta_rule(
    v_values,
    state,
    tile_in_head,
    row_group,
    row_permutation,
    normalized_k,
    alpha,
    beta,
):
    """The delta rule on the thread's rows of one tile, in registers: state *= alpha; v_new = (v - state k) beta;
    state += k v_new."""
    prediction = [[Float32(0.0)] * 2 for _ in range(ROWS_PER_GROUP)]
    for quad in cutlass.range_constexpr(QUADS):
        for element in cutlass.range_constexpr(QUAD_ELEMENTS):
            for held_row in cutlass.range_constexpr(0, ROWS_PER_GROUP, 2):
                (state[held_row, quad, element], state[held_row + 1, quad, element]) = (
                    cute.arch.fma_packed_f32x2(
                        src_a=(
                            state[held_row, quad, element],
                            state[held_row + 1, quad, element],
                        ),
                        src_b=(alpha, alpha),
                        src_c=(Float32(0.0), Float32(0.0)),
                    )
                )
                (
                    prediction[held_row][quad // 2],
                    prediction[held_row + 1][quad // 2],
                ) = cute.arch.fma_packed_f32x2(
                    src_a=(
                        state[held_row, quad, element],
                        state[held_row + 1, quad, element],
                    ),
                    src_b=(normalized_k[quad, element], normalized_k[quad, element]),
                    src_c=(
                        prediction[held_row][quad // 2],
                        prediction[held_row + 1][quad // 2],
                    ),
                )
    prediction_0 = _row_group_sum(prediction)
    head_row = tile_in_head * TILE_ROWS + ROWS_PER_GROUP * row_group + row_permutation
    v_new_0 = (Float32(v_values[head_row]) - prediction_0) * beta
    v_new = [v_new_0]
    for held_row in cutlass.range_constexpr(1, ROWS_PER_GROUP):
        v_new.append(
            cute.arch.shuffle_sync_bfly(v_new_0, offset=held_row << PERMUTATION_SHIFT)
        )
    for quad in cutlass.range_constexpr(QUADS):
        for element in cutlass.range_constexpr(QUAD_ELEMENTS):
            for held_row in cutlass.range_constexpr(0, ROWS_PER_GROUP, 2):
                (state[held_row, quad, element], state[held_row + 1, quad, element]) = (
                    cute.arch.fma_packed_f32x2(
                        src_a=(
                            normalized_k[quad, element],
                            normalized_k[quad, element],
                        ),
                        src_b=(v_new[held_row], v_new[held_row + 1]),
                        src_c=(
                            state[held_row, quad, element],
                            state[held_row + 1, quad, element],
                        ),
                    )
                )


@cute.jit
def _gdn_tile_update(
    tile,
    v_values,
    state,
    tile_in_head,
    row_group,
    lane_in_group,
    row_permutation,
    normalized_k,
    alpha,
    beta,
):
    """The delta rule on one FP32 tile (64 head_dim_v rows) of the state ring, in place. Row group row_group owns
    rows 4 row_group + (row_permutation ^ held_row)."""
    tile_rows = _tile_rows(row_group, row_permutation)
    _load_tile(tile, state, tile_rows, lane_in_group)
    _delta_rule(
        v_values,
        state,
        tile_in_head,
        row_group,
        row_permutation,
        normalized_k,
        alpha,
        beta,
    )
    _store_tile(tile, state, tile_rows, lane_in_group)


@cute.jit
def _gdn_tile_output(
    state,
    gdn_out,
    tile_in_head,
    row_group,
    lane_in_group,
    row_permutation,
    normalized_q,
):
    """core = sum over head_dim_qk of state q for the thread's rows; one thread per row writes held row 0's value
    (BF16)."""
    partial = [[Float32(0.0)] * 2 for _ in range(ROWS_PER_GROUP)]
    for quad in cutlass.range_constexpr(QUADS):
        for element in cutlass.range_constexpr(QUAD_ELEMENTS):
            for held_row in cutlass.range_constexpr(0, ROWS_PER_GROUP, 2):
                (partial[held_row][quad // 2], partial[held_row + 1][quad // 2]) = (
                    cute.arch.fma_packed_f32x2(
                        src_a=(
                            state[held_row, quad, element],
                            state[held_row + 1, quad, element],
                        ),
                        src_b=(
                            normalized_q[quad, element],
                            normalized_q[quad, element],
                        ),
                        src_c=(
                            partial[held_row][quad // 2],
                            partial[held_row + 1][quad // 2],
                        ),
                    )
                )
    core_0 = _row_group_sum(partial)
    head_row = tile_in_head * TILE_ROWS + ROWS_PER_GROUP * row_group + row_permutation
    if (lane_in_group & ((1 << PERMUTATION_SHIFT) - 1)) == 0:
        gdn_out[head_row] = BFloat16(core_0)


@cute.jit
def _compute_warpgroup(
    state_ring,
    operand_v,
    operand_gates,
    operand_token_v_head,
    qk_ring,
    head_ring,
    barriers: RingBarriers,
    thread_in_warpgroup,
    config: cutlass.Constexpr,
    token_qk_head_claims,
):
    """The compute warpgroup: both tiles of every (token, v_head): the (token, qk_head)'s normalized q / k from the
    q/k ring (one entry per (token, qk_head) started in this CTA, see _qk_helper_warp), v and gates from the operand
    ring, tile t of the c-th (token, v_head) from ring slot 2 c + t, the tile's core outputs into its head-ring
    stage."""
    heads_per_qk = config.num_heads_v // NUM_HEADS_QK
    single_claim_start = token_qk_head_claims * heads_per_qk
    # rows ROWS_PER_GROUP row_group ..
    row_group = thread_in_warpgroup // ROW_GROUP_THREADS
    lane_in_group = thread_in_warpgroup % ROW_GROUP_THREADS
    row_permutation = (lane_in_group >> PERMUTATION_SHIFT) & (ROWS_PER_GROUP - 1)
    token_v_head_count = Int32(0)
    token_qk_head_count = Int32(-1)
    cute.arch.mbarrier_wait(barriers.operand_full, 0)
    token_v_head = operand_token_v_head[0]
    while token_v_head >= 0:
        operand_stage = token_v_head_count % config.operand_stages
        if token_v_head >= single_claim_start or token_v_head % heads_per_qk == 0:
            token_qk_head_count = token_qk_head_count + 1
        qk_stage = token_qk_head_count % config.qk_stages
        cute.arch.mbarrier_wait(
            barriers.qk_full + qk_stage, (token_qk_head_count // config.qk_stages) % 2
        )
        normalized_k = _load_quads(qk_ring[qk_stage, 1, None], lane_in_group)
        alpha = operand_gates[operand_stage, 0]
        beta = operand_gates[operand_stage, 1]
        head_stage = token_v_head_count % config.head_stages
        cute.arch.mbarrier_wait(
            barriers.head_empty + head_stage,
            ((token_v_head_count // config.head_stages) % 2) ^ 1,
        )
        for tile_in_head in cutlass.range_constexpr(TILES_PER_HEAD):
            tile_count = token_v_head_count * TILES_PER_HEAD + tile_in_head
            state_stage = tile_count % config.state_stages
            cute.arch.mbarrier_wait(
                barriers.state_full + state_stage,
                (tile_count // config.state_stages) % 2,
            )
            state = _new_tile_state()
            _gdn_tile_update(
                state_ring[state_stage, None, None],
                operand_v[operand_stage, None],
                state,
                tile_in_head,
                row_group,
                lane_in_group,
                row_permutation,
                normalized_k,
                alpha,
                beta,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(barriers.state_written + state_stage)
            normalized_q = _load_quads(qk_ring[qk_stage, 0, None], lane_in_group)
            _gdn_tile_output(
                state,
                head_ring[head_stage, None],
                tile_in_head,
                row_group,
                lane_in_group,
                row_permutation,
                normalized_q,
            )
        cute.arch.mbarrier_arrive(barriers.head_full + head_stage)
        cute.arch.mbarrier_arrive(barriers.operand_empty + operand_stage)
        if (
            token_v_head >= single_claim_start
            or token_v_head % heads_per_qk == heads_per_qk - 1
        ):
            cute.arch.mbarrier_arrive(barriers.qk_empty + qk_stage)
        token_v_head_count = token_v_head_count + 1
        operand_stage = token_v_head_count % config.operand_stages
        cute.arch.mbarrier_wait(
            barriers.operand_full + operand_stage,
            (token_v_head_count // config.operand_stages) % 2,
        )
        token_v_head = operand_token_v_head[operand_stage]


@cute.jit
def _compute_direct(
    ssm_state,
    indices,
    operand_v,
    operand_gates,
    qk_ring,
    head_ring,
    barriers: RingBarriers,
    token_v_head,
    tile_in_head,
    thread_in_warpgroup,
    config: cutlass.Constexpr,
):
    """Direct state (one (token, v_head) per CTA): this warpgroup loads tile tile_in_head of its FP32 state from global
    memory into registers at kernel start (overlapping the input loads and the conv), runs the delta rule once q / k,
    v and the gates are in their rings, puts the tile's 64 core outputs into the head ring and, after the norm, stores
    the tile straight back to global memory. No shared-memory state round trip."""
    row_group = thread_in_warpgroup // ROW_GROUP_THREADS
    lane_in_group = thread_in_warpgroup % ROW_GROUP_THREADS
    row_permutation = (lane_in_group >> PERMUTATION_SHIFT) & (ROWS_PER_GROUP - 1)
    token, head_v = _token_and_head_v(token_v_head, config.num_heads_v)
    slot = indices[token]
    live = slot > 0
    # the tile's address with its 16-byte alignment (the pool and its slot stride are 16-byte multiples, checked by
    # the API): an offset iterator loses it, and the loads and stores below would be 4-byte instead of 16-byte
    tile_address = get_ptr_as_int64(
        ssm_state,
        Int64(slot if live else 0) * config.state_slot_stride
        + head_v * HEAD_STATE_ELEMENTS
        + tile_in_head * TILE_ELEMENTS,
    )
    tile = cute.make_tensor(
        cute.make_ptr(Float32, tile_address, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((TILE_ROWS, HEAD_DIM), stride=(HEAD_DIM, 1)),
    )
    tile_rows = _tile_rows(row_group, row_permutation)
    state = _new_tile_state()
    # padding tokens load (slot 0's tile) and compute like live ones, but store nothing and output zeros: no branch
    # around the loads, whose merge would wait for them
    _load_tile(tile, state, tile_rows, lane_in_group)
    cute.arch.mbarrier_wait(barriers.qk_full, 0)
    normalized_k = _load_quads(qk_ring[0, 1, None], lane_in_group)
    cute.arch.mbarrier_wait(barriers.operand_full, 0)
    alpha = operand_gates[0, 0]
    beta = operand_gates[0, 1]
    _delta_rule(
        operand_v[0, None],
        state,
        tile_in_head,
        row_group,
        row_permutation,
        normalized_k,
        alpha,
        beta,
    )
    normalized_q = _load_quads(qk_ring[0, 0, None], lane_in_group)
    _gdn_tile_output(
        state,
        head_ring[0, None],
        tile_in_head,
        row_group,
        lane_in_group,
        row_permutation,
        normalized_q,
    )
    cute.arch.mbarrier_arrive(barriers.head_full)
    cute.arch.mbarrier_arrive(barriers.operand_empty)
    cute.arch.mbarrier_arrive(barriers.qk_empty)
    # the state stores once the norm is done (head_empty): issued earlier, they hold up its shared-memory loads and
    # stores
    cute.arch.mbarrier_wait(barriers.head_empty, 0)
    if live:
        _store_tile(tile, state, tile_rows, lane_in_group)


# ---------------------------------------------------------------- launch
@cute.jit
def run_cutedsl_gdn(
    qkv: cute.Tensor,
    z: cute.Tensor,
    hidden: cute.Tensor,
    ba_weight: cute.Tensor,
    conv_state: cute.Tensor,
    conv_weight: cute.Tensor,
    ssm_state: cute.Tensor,
    indices: cute.Tensor,
    A_log: cute.Tensor,
    dt_bias: cute.Tensor,
    norm_weight: cute.Tensor,
    out_scale: Optional[cute.Tensor],
    out: cute.Tensor,
    tickets: cute.Tensor,
    eps: Float32,
    num_tokens: Int32,
    token_qk_head_claims: Int32,
    grid_ctas: Int32,
    config: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    cutedsl_gdn_kernel(
        qkv,
        z,
        hidden,
        ba_weight,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
        eps,
        num_tokens,
        token_qk_head_claims,
        config,
    ).launch(
        grid=(grid_ctas, 1, 1),
        block=(CTA_THREADS, 1, 1),
        stream=stream,
        max_number_threads=[CTA_THREADS, 1, 1],
        min_blocks_per_mp=1,
    )


@cute.jit
def run_cutedsl_gdn_ba_input(
    qkv: cute.Tensor,
    z: cute.Tensor,
    ba: cute.Tensor,
    conv_state: cute.Tensor,
    conv_weight: cute.Tensor,
    ssm_state: cute.Tensor,
    indices: cute.Tensor,
    A_log: cute.Tensor,
    dt_bias: cute.Tensor,
    norm_weight: cute.Tensor,
    out_scale: Optional[cute.Tensor],
    out: cute.Tensor,
    tickets: cute.Tensor,
    eps: Float32,
    num_tokens: Int32,
    token_qk_head_claims: Int32,
    grid_ctas: Int32,
    config: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    threads = config.cta_threads
    kernel = cutedsl_gdn_ba_input_kernel(
        qkv,
        z,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
        eps,
        num_tokens,
        token_qk_head_claims,
        config,
    )
    if cutlass.const_expr(config.pair_tiles):
        kernel.launch(
            grid=(grid_ctas, 1, 1),
            block=(threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            max_number_threads=[threads, 1, 1],
            min_blocks_per_mp=1,
        )
    else:
        kernel.launch(
            grid=(grid_ctas, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
            max_number_threads=[threads, 1, 1],
            min_blocks_per_mp=1,
        )


# state_stages 6 x 32 KB and input_stages 3 x 6400 B: about 216 of the 227 KB of shared memory.
DEFAULT_CONFIG = dict(
    state_stages=6,
    input_stages=3,
    operand_stages=2,
    qk_stages=3,
    head_stages=2,
    store_groups=1,
)
DEFAULT_STATIC_CLAIMS = (
    4  # static claims per resident CTA, the rest claimed through CLC
)
# one (token, v_head) per claim (the R of a (token, qk_head) on up to R CTAs, ordered by tickets) while the batch size
# x num_heads_v (token, v_head)s are at most this many per SM; above it whole (token, qk_head) claims (its R v heads in
# one CTA). With 148 SMs: 27B splits up to BS 4, 35B up to BS 6 (measured)
DEFAULT_SPLIT_TOKEN_V_HEADS_PER_SM = 1.5
DIRECT_STATE_STAGES = 1  # the (unused) state ring of a direct-state launch


def token_qk_head_claim_count(
    batch_size: int,
    num_heads_v: int,
    resident_ctas: int,
    split_token_v_heads_per_sm: float,
    split_tail: bool = True,
) -> int:
    """How many claims take a whole (token, qk_head): none while the (token, v_head)s are few
    (split_token_v_heads_per_sm), else every one, except that when the (token, qk_head)s leave a last round of at most
    half the SMs (count % SMs <= SMs / 2) those are claimed one (token, v_head) at a time, so the last round spreads
    over all SMs."""
    token_qk_heads = batch_size * NUM_HEADS_QK
    if batch_size * num_heads_v <= split_token_v_heads_per_sm * resident_ctas:
        return 0
    tail = token_qk_heads % resident_ctas
    return (
        token_qk_heads - tail
        if split_tail and 0 < tail <= resident_ctas // 2
        else token_qk_heads
    )


def grid_ctas(num_claims: int, resident_ctas: int, static_claims: int) -> int:
    return min(num_claims, resident_ctas) + max(
        0, num_claims - static_claims * resident_ctas
    )


def _flat(t: torch.Tensor, align: int = 16) -> cute.Tensor:
    """A dynamic 1-D view covering a (possibly strided) tensor's whole footprint."""
    n = 1 + sum((d - 1) * s for d, s in zip(t.shape, t.stride(), strict=True))
    return from_dlpack(
        t.detach().as_strided((n,), (1,)), assumed_align=align
    ).mark_layout_dynamic()


def conv_layout_of(conv_state: torch.Tensor) -> Optional[int]:
    """The conv pool's layout code, or None if neither layout (or misaligned for the bulk copies)."""
    slot_stride, channel_stride, tap_stride = conv_state.stride()
    if conv_state.data_ptr() % 16 or slot_stride % 8:
        return None
    if channel_stride == CONV_STATE_LEN and tap_stride == 1:
        return CONV_DIM_FIRST
    if channel_stride == 1 and tap_stride % 8 == 0:
        return CONV_CHANNEL_LAST
    return None


class CuteDslGdn:
    """Host side of the BA-projection kernel for one geometry and output gate (``sigmoid_gate``): compiles per binding
    (conv / state strides, parameter dtypes, output dtype) and launches on the current stream. ``compile`` and
    ``__call__`` take the block's operands in the block's order, with b and a given as ``hidden, ba_weight``; ``out``
    is ``[batch_size, num_heads_v, 128]`` BF16 (y) or FP8 E4M3 (y / ``out_scale``; ``out_scale`` is unused for BF16).
    ``tickets`` is the caller's ``[TICKETS]`` int32 q / k history ticket array, zero before its first launch and left
    zero by each launch; launches that may overlap (other streams) need separate arrays."""

    launcher = staticmethod(run_cutedsl_gdn)

    def __init__(
        self,
        device: torch.device,
        eps: float,
        num_heads_v: int,
        d_model: int,
        config=None,
        static_claims: Optional[int] = None,
        split_token_v_heads_per_sm: Optional[float] = None,
        split_tail: bool = True,
        sigmoid_gate: bool = False,
    ):
        self.device = device
        self.eps = float(eps)
        self.num_heads_v = num_heads_v
        self.d_model = d_model
        self.config = dict(DEFAULT_CONFIG, **(config or {}))
        self.static_claims = (
            DEFAULT_STATIC_CLAIMS if static_claims is None else static_claims
        )
        self.resident_ctas = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
        self.split_token_v_heads_per_sm = (
            DEFAULT_SPLIT_TOKEN_V_HEADS_PER_SM
            if split_token_v_heads_per_sm is None
            else split_token_v_heads_per_sm
        )
        self.split_tail = split_tail
        self.sigmoid_gate = bool(sigmoid_gate)
        # small-batch paths (the ba-input kernel sets them): direct state, and pair tiles with it
        self.direct_state = False
        self.pair_tiles = False
        self.compiled: dict = {}

    def token_qk_head_claims(self, batch_size: int) -> int:
        return token_qk_head_claim_count(
            batch_size,
            self.num_heads_v,
            self.resident_ctas,
            self.split_token_v_heads_per_sm,
            self.split_tail,
        )

    def direct(self, batch_size: int) -> bool:
        """Direct state when every (token, v_head) is its own claim and the claims fit in one CTA per SM."""
        return (
            self.direct_state
            and self.token_qk_head_claims(batch_size) == 0
            and batch_size * self.num_heads_v <= self.resident_ctas
        )

    def pair(self, batch_size: int) -> bool:
        """Direct state on CTA pairs (one tile per CTA) while two CTAs per (token, v_head) fit in one CTA per SM."""
        return (
            self.pair_tiles
            and self.direct(batch_size)
            and 2 * batch_size * self.num_heads_v <= self.resident_ctas
        )

    def key(self, batch_size, conv_state, ssm_state, A_log, dt_bias, norm_weight, out):
        return (
            self.direct(batch_size),
            self.pair(batch_size),
            conv_layout_of(conv_state),
            tuple(conv_state.stride()),
            ssm_state.stride(0),
            A_log.dtype,
            dt_bias.dtype,
            norm_weight.dtype,
            out.dtype,
        )

    def _ba_args(self, *ba_operands) -> tuple:
        """The kernel arguments that carry b and a: here hidden and ba_weight."""
        hidden, ba_weight = ba_operands
        return (_flat(hidden), from_dlpack(ba_weight.reshape(-1), assumed_align=16))

    def _kernel_fields(self) -> dict:
        """The KernelConfig fields that select this class's kernel."""
        return dict(num_heads_v=self.num_heads_v, d_model=self.d_model, ba_input=False)

    def _args(
        self,
        qkv,
        z,
        ba_operands,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
    ):
        batch_size = qkv.shape[0]
        hv = self.num_heads_v
        z2 = z.as_strided((batch_size, hv * HEAD_DIM), (z.stride(0), 1))
        if out.dtype == torch.bfloat16:
            out_view = _flat(out.reshape(-1))
            scale_view = None
        elif out.dtype == torch.float8_e4m3fn:
            if out_scale is None:
                raise ValueError("cutedsl: an FP8 out needs out_scale")
            out_view = from_dlpack(
                out.view(torch.uint8).reshape(-1), assumed_align=16
            ).mark_layout_dynamic()
            out_view.element_type = cutlass.Float8E4M3FN
            scale_view = from_dlpack(out_scale.reshape(1), assumed_align=4)
        else:
            raise ValueError(f"cutedsl: out must be BF16 or FP8 E4M3, got {out.dtype}")
        return (
            from_dlpack(qkv, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(z2, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            *self._ba_args(*ba_operands),
            _flat(conv_state),
            from_dlpack(conv_weight.reshape(-1), assumed_align=16),
            _flat(ssm_state),
            from_dlpack(indices, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(A_log, assumed_align=4),
            from_dlpack(dt_bias, assumed_align=4),
            from_dlpack(norm_weight, assumed_align=4),
            scale_view,
            out_view,
            from_dlpack(tickets, assumed_align=16),
        )

    def _kernel_config(self, batch_size, conv_state, ssm_state) -> KernelConfig:
        layout = conv_layout_of(conv_state)
        if layout is None:
            raise NotImplementedError(
                "cutedsl: conv_state must be [num_slots, conv_dim, 3] with stride(1, 2) == (3, 1) or "
                "stride(1) == 1, 16-byte aligned slots and taps; got strides "
                + str(list(conv_state.stride()))
            )
        direct = self.direct(batch_size)
        stages = dict(self.config)
        if direct:
            stages["state_stages"] = DIRECT_STATE_STAGES
        return KernelConfig(
            **self._kernel_fields(),
            conv_layout=layout,
            conv_slot_stride=conv_state.stride(0),
            conv_tap_stride=conv_state.stride(2),
            state_slot_stride=ssm_state.stride(0),
            sigmoid_gate=self.sigmoid_gate,
            resident_ctas=self.resident_ctas,
            static_claims=self.static_claims,
            direct_state=direct,
            pair_tiles=self.pair(batch_size),
            **stages,
        )

    def _compile(
        self,
        qkv,
        z,
        ba_operands,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
    ):
        batch_size = qkv.shape[0]
        key = self.key(
            batch_size, conv_state, ssm_state, A_log, dt_bias, norm_weight, out
        )
        if key in self.compiled:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("cutedsl: compile requested inside CUDA-graph capture")
        args = self._args(
            qkv,
            z,
            ba_operands,
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            tickets,
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        self.compiled[key] = cute.compile(
            self.launcher,
            *args,
            Float32(self.eps),
            Int32(batch_size),
            Int32(0),
            Int32(1),
            self._kernel_config(batch_size, conv_state, ssm_state),
            stream,
        )

    def _launch(
        self,
        qkv,
        z,
        ba_operands,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
    ):
        batch_size = qkv.shape[0]
        assert batch_size <= MAX_TOKENS
        key = self.key(
            batch_size, conv_state, ssm_state, A_log, dt_bias, norm_weight, out
        )
        compiled = self.compiled.get(key)
        if compiled is None:
            raise RuntimeError(
                "cutedsl: no kernel compiled for this binding; run it once eagerly first"
            )
        token_qk_head_claims = self.token_qk_head_claims(batch_size)
        num_claims = (
            token_qk_head_claims
            + batch_size * self.num_heads_v
            - token_qk_head_claims * (self.num_heads_v // NUM_HEADS_QK)
        )
        args = self._args(
            qkv,
            z,
            ba_operands,
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            tickets,
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(
            *args,
            Float32(self.eps),
            Int32(batch_size),
            Int32(token_qk_head_claims),
            Int32(
                2 * num_claims
                if self.pair(batch_size)
                else grid_ctas(num_claims, self.resident_ctas, self.static_claims)
            ),
            stream,
        )

    def compile(
        self,
        qkv,
        z,
        hidden,
        ba_weight,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
    ):
        self._compile(
            qkv,
            z,
            (hidden, ba_weight),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            tickets,
        )

    def __call__(
        self,
        qkv,
        z,
        hidden,
        ba_weight,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
    ):
        self._launch(
            qkv,
            z,
            (hidden, ba_weight),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            tickets,
        )


class CuteDslGdnBaInput(CuteDslGdn):
    """Host side of the ba-input kernel: as :class:`CuteDslGdn`, with b and a given as one ``ba`` tensor
    ``[batch_size, 2 num_heads_v]`` BF16 (columns contiguous, 16-byte-multiple row stride) in place of
    ``hidden, ba_weight``. The batch size selects the path: pair tiles (``pair_tiles``, the BS 1-2 optimization),
    direct state (``direct_state``, the BS 3-4 optimization), or the state ring; each path compiles separately."""

    launcher = staticmethod(run_cutedsl_gdn_ba_input)

    def __init__(
        self,
        device: torch.device,
        eps: float,
        num_heads_v: int,
        config=None,
        static_claims: Optional[int] = None,
        split_token_v_heads_per_sm: Optional[float] = None,
        split_tail: bool = True,
        sigmoid_gate: bool = False,
        direct_state: bool = True,
        pair_tiles: bool = True,
    ):
        super().__init__(
            device,
            eps,
            num_heads_v,
            0,
            config,
            static_claims,
            split_token_v_heads_per_sm,
            split_tail,
            sigmoid_gate,
        )
        self.direct_state = direct_state
        self.pair_tiles = pair_tiles

    def _ba_args(self, *ba_operands) -> tuple:
        (ba,) = ba_operands
        return (from_dlpack(ba, assumed_align=16).mark_layout_dynamic(leading_dim=1),)

    def _kernel_fields(self) -> dict:
        return dict(num_heads_v=self.num_heads_v, d_model=0, ba_input=True)

    def compile(  # type: ignore[override]
        self,
        qkv,
        z,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
    ):
        self._compile(
            qkv,
            z,
            (ba,),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            tickets,
        )

    def __call__(  # type: ignore[override]
        self,
        qkv,
        z,
        ba,
        conv_state,
        conv_weight,
        ssm_state,
        indices,
        A_log,
        dt_bias,
        norm_weight,
        out_scale,
        out,
        tickets,
    ):
        self._launch(
            qkv,
            z,
            (ba,),
            conv_state,
            conv_weight,
            ssm_state,
            indices,
            A_log,
            dt_bias,
            norm_weight,
            out_scale,
            out,
            tickets,
        )
