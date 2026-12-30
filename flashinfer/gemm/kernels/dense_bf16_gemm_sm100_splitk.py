# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell low-M BF16/FP16 GEMM with an in-kernel cluster split-K reduction.

Each cluster rank accumulates an exact K slice in FP32. The public
``A[M, K] @ B[K, N]`` problem is swapped internally, so tile dimensions below
use kernel coordinates: kernel-M carries public N and kernel-N carries public M.

Split-K reduce-scatter epilogue:
  * Each epilogue thread holds its TMEM fragment as 16 B chunks (4 FP32 values).
    The chunks are split over min(split_k, chunks) owner ranks; shares differ by
    at most one chunk, and each share is a contiguous token range of the tile.
  * Every rank sends the other owners' chunks from registers (st.async.v4 into
    the owner's mailbox slot, crediting its reduce mbarrier).
  * Each owner waits on its mbarrier, starts from its own partial and adds the
    peers' slots in rank order (FADD2; deterministic run-to-run, though the FP32
    summation order differs per owner), casts, and stores its token range.
"""

from __future__ import annotations

import dataclasses
import functools
import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack, make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
    LamportPeerStoreConfig,
    bind_peer_store_args,
    make_lamport_peer_store_config,
    split_peer_store_config,
    store_tile_to_peers,
)

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N carries public M; a larger M runs more token tiles.
_SUPPORTED_MMA_N = tuple(range(8, 129, 8))

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4, 8)

#: Largest public M this split-K kernel serves.
_MAX_M = 256

#: Largest public M profiled by the M <= 32 multi-stage sweep; larger M uses a
#: tighter pruning rule in ``_prune_autotune_tactics`` (<= 4 token tiles, deepest
#: SMEM stage per config).
_LOW_M_SWEEP_MAX_M = 32

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: Epilogue threads (warps 4-7), and FP32 values per 16 B DSMEM store of each.
_EPILOG_THREADS = 128
_CHUNK_VALUES = 4

#: Named barrier ordering PDL launch_dependents after TMEM allocation (MMA warp + one DMA warp).
# Uses ID 2 to stay distinct from barrier 0 (CTA sync) and barrier 1 (store_tile_to_peers).
_PDL_TMEM_READY_BARRIER_ID = 2
_PDL_TMEM_READY_THREADS = 64

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: TMA global tensor strides must be multiples of 16 bytes.
_TMA_STRIDE_ALIGN_BYTES = 16

#: A/B pipeline stage bounds. One stage is useful only for a single K tile.
_MIN_AB_STAGES = 1
_DEFAULT_MIN_AB_STAGES = 2
_DEFAULT_MAX_AB_STAGES = 12
_MAX_AB_STAGES = 18


@dataclasses.dataclass(frozen=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _owner_chunks(tactic: SplitKTactic) -> tuple[tuple[int, int], ...]:
    """(first, count) of each reduce owner's 16 B register chunks per epilogue thread."""
    chunks = tactic.mma_m * tactic.mma_n // _EPILOG_THREADS // _CHUNK_VALUES
    owners = min(tactic.split_k, chunks)
    base, extra = divmod(chunks, owners)
    return tuple((g * base + min(g, extra), base + (g < extra)) for g in range(owners))


@functools.cache
def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
    reduce_scatter: bool = False,
) -> int:
    """Mirror the device allocator's shared-memory layout; the reduce-scatter
    mailbox holds only the largest owner share."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES

    if tactic.split_k == 1:
        return cursor

    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + (tactic.split_k - 1)
            * (
                _EPILOG_THREADS
                * _CHUNK_VALUES
                * _FP32_BYTES
                * max(count for _, count in _owner_chunks(tactic))
                if reduce_scatter
                else tactic.mma_m * tactic.mma_n * _FP32_BYTES
            ),
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def _arch(device_index: int) -> str:
    """CuTeDSL arch whose per-CTA SMEM capacity the device provides."""
    if _torch.cuda.get_device_capability(device_index) == (10, 7):
        return "sm_107"
    return "sm_100"


@functools.cache
def _smem_capacity_bytes_for_arch(arch: str) -> int:
    return utils.get_smem_capacity_in_bytes(arch)


def _smem_capacity_bytes(device_index: int) -> int:
    return _smem_capacity_bytes_for_arch(_arch(device_index))


@functools.cache
def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages, reduce_scatter=True) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int | None = None,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``.

    ``smem_capacity`` defaults to the current device's per-CTA capacity.
    """
    if smem_capacity is None:
        smem_capacity = _smem_capacity_bytes(_torch.cuda.current_device())
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], "
            f"got {tactic.ab_stages}"
        )
    if not 1 <= m <= _MAX_M:
        raise ValueError(f"requires 1 <= M <= {_MAX_M}, got {m}")
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if k <= 0 or k % _CTA_K:
        raise ValueError(f"K must be a positive multiple of CTA_K={_CTA_K}, got {k}")
    if (k // _CTA_K) % tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={_CTA_K} does not divide evenly across "
            f"split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages, reduce_scatter=True)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity)}"
        )


def autotune_tactics(
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int | None = None,
) -> list[SplitKTactic]:
    """Return valid tactics in the shape-specific stage window (M <= 256).

    ``smem_capacity`` defaults to the current device's per-CTA capacity.
    """
    if not 1 <= m <= _MAX_M:
        return []
    device = _torch.cuda.current_device()
    if smem_capacity is None:
        smem_capacity = _smem_capacity_bytes(device)
    tactics: list[SplitKTactic] = []
    for mma_m in _SUPPORTED_MMA_M:
        for mma_n in _SUPPORTED_MMA_N:
            for split_k in _SUPPORTED_SPLIT_K:
                min_stages = _MIN_AB_STAGES if k == _CTA_K else _DEFAULT_MIN_AB_STAGES
                base = SplitKTactic(mma_m, mma_n, split_k, min_stages)
                try:
                    validate_tactic(base, m, n, k, smem_capacity=smem_capacity)
                except ValueError:
                    continue
                max_stages = _max_ab_stages_for(base, smem_capacity)
                # Short K favors shallow pipelines; for long K the in-flight
                # floor in _prune_autotune_tactics prunes the shallow stages.
                if k <= 4 * _CTA_K:
                    max_stages = min(max_stages, 6)
                # Retain a non-wrapping power-of-two ring for cheap stage indexing.
                stage_limit = 1 << (k // _CTA_K // split_k).bit_length()
                tactics.extend(
                    dataclasses.replace(base, ab_stages=ab_stages)
                    for ab_stages in range(
                        min(min_stages, stage_limit),
                        min(max_stages, stage_limit) + 1,
                    )
                )
    if not tactics:
        return tactics
    default = default_tactic(m, n, k)
    sm_count = _torch.cuda.get_device_properties(device).multi_processor_count
    return _prune_autotune_tactics(tactics, default, m, n, k, device, sm_count)


@functools.cache
def _max_active_clusters(device_index: int, split_k: int) -> int:
    # HardwareInfo reads attributes of device_id (default 0) and loads its probe
    # kernel in the current context, so both must name the same device and the
    # primary context must already be initialized.
    _torch.cuda.init()
    with _torch.cuda.device(device_index):
        _torch.cuda.current_stream(device_index)
        return utils.HardwareInfo(device_id=device_index).get_max_active_clusters(
            split_k
        )


# Weight bytes the ring should keep in flight per CTA (9 stages of a 64-row
# tile): with M <= 32 the weight stream is what the pipeline has to cover.
_WEIGHT_BYTES_IN_FLIGHT = 9 * 64 * _CTA_K * 2


def _prune_autotune_tactics(
    tactics: list[SplitKTactic],
    default: SplitKTactic,
    m: int,
    n: int,
    k: int,
    device: int,
    sm_count: int,
) -> list[SplitKTactic]:
    """Keep the tactics that can beat the default; see the rules below.

    The rules are the same on every GPU; SM count and cluster capacity are
    queried from the device.  Winners fill one co-resident wave (clusters must
    fit their GPC) and keep at least ~144 KB of weights in flight; GPUs with
    more bandwidth per SM want deeper rings, so every stage from that target up
    is kept.  A cold-L2 CUPTI sweep of every tactic (B200 and B300, M=1..32,
    N=128..8192, K=768..40960) kept the best tactic within 2.1% with only the
    target stage per config; the deeper stages only add tactics.
    """

    def tiles(mma_n: int) -> int:
        return (m + mma_n - 1) // mma_n

    def grid(x: SplitKTactic) -> int:
        return (n + x.mma_m - 1) // x.mma_m * tiles(x.mma_n) * x.split_k

    def fits(x: SplitKTactic) -> bool:
        capacity = (
            sm_count if x.split_k == 1 else _max_active_clusters(device, x.split_k)
        )
        return grid(x) // x.split_k <= capacity

    # A narrower mma_n covering M with as many token tiles is pure padding.
    # Above M=32, cap token_tiles at 4 to avoid excessive weight reloads and
    # keep the autotune candidate set small (<= 8 tactics per shape).
    kept_mma_n = {
        mn
        for mn in _SUPPORTED_MMA_N
        if not any(w < mn and tiles(w) == tiles(mn) for w in _SUPPORTED_MMA_N)
        and (m <= _LOW_M_SWEEP_MAX_M or tiles(mn) <= 4)
    }
    cands = [x for x in tactics if x.mma_n in kept_mma_n]
    if not cands:
        return [t for t in tactics if t == default]

    min_mma_n = min(x.mma_n for x in cands)
    fits_64 = {(x.mma_n, x.split_k) for x in cands if x.mma_m == 64 and fits(x)}
    fullest: dict[int, int] = {}
    same_n_map: dict[int, list[SplitKTactic]] = {}
    for x in cands:
        same_n_map.setdefault(x.mma_n, []).append(x)
        if fits(x):
            fullest[x.mma_n] = max(fullest.get(x.mma_n, 0), grid(x))

    # Grid fill thresholds per mma_n.
    min_grid_by_n: dict[int, int] = {}
    best_fit_by_n: dict[int, tuple[int, float]] = {}
    for mn, same_n in same_n_map.items():
        fitting = [x for x in same_n if fits(x)]
        if not fitting:
            min_grid_by_n[mn] = min(grid(x) for x in same_n)
        else:
            best = max(grid(x) for x in fitting)
            split = min(x.split_k for x in fitting if grid(x) == best)
            alpha = 0.5 if k // _CTA_K // split <= 2 else 0.75
            best_fit_by_n[mn] = (best, alpha)

    windows: dict[tuple[int, int, int], list[int]] = {}
    for x in tactics:
        windows.setdefault((x.mma_m, x.mma_n, x.split_k), []).append(x.ab_stages)
    for w in windows.values():
        w.sort()

    def keep(t: SplitKTactic) -> bool:
        if t.mma_n not in kept_mma_n:
            return False
        # mma_m=128 halves the CTAs; it only won on long, wide shapes where the
        # 64-row tile at the same (mma_n, split_k) cannot fit one wave.
        if t.mma_m == 128 and (n < 2048 or k < 2048 or (t.mma_n, t.split_k) in fits_64):
            return False
        # A coarser mma_n saves a weight pass but halves the CTAs; keep it only
        # when its fullest one-wave grid still occupies >= 40% of the SMs.
        if t.mma_n > min_mma_n and fullest.get(t.mma_n, 0) < 0.4 * sm_count:
            return False
        # Grid fill per mma_n: one-wave grids within 0.75x of the fullest; split 1
        # (no DSMEM reduction) down to 0.5x, and any split when the fullest grid
        # leaves each CTA <= 2 K blocks.  Without a one-wave grid keep the smallest.
        if t.mma_n not in best_fit_by_n:
            if grid(t) != min_grid_by_n[t.mma_n]:
                return False
        else:
            best, alpha = best_fit_by_n[t.mma_n]
            if not fits(t) or not (
                grid(t) >= alpha * best or (t.split_k == 1 and 2 * grid(t) >= best)
            ):
                return False
        # ab_stages: for M <= 32, keep the shallowest window stage reaching the
        # in-flight target and every deeper one; for M > 32, keep only the deepest
        # SMEM-fitting stage per (mma_m, mma_n, split_k) to bound autotune cost.
        window = windows[(t.mma_m, t.mma_n, t.split_k)]
        if m > _LOW_M_SWEEP_MAX_M:
            return t.ab_stages == window[-1]
        deep = [
            s for s in window if t.mma_m * _CTA_K * 2 * s >= _WEIGHT_BYTES_IN_FLIGHT
        ]
        return t.ab_stages >= (deep[0] if deep else window[-1])

    return [t for t in tactics if t == default or keep(t)]


def default_tactic(m: int, n: int, k: int) -> SplitKTactic:
    """Choose the default tactic: the fullest one-wave grid.

    One token tile (the narrowest ``mma_n`` covering M) and 64-row weight
    tiles, stepping up to 128-row tiles when 64-row tiles spill past one wave
    and 128-row tiles fit; split K as far as the clusters still fit one
    co-resident wave (the rule ``_prune_autotune_tactics`` keeps), on the current
    device.
    """
    mma_n = next((w for w in _SUPPORTED_MMA_N if w >= m), _SUPPORTED_MMA_N[-1])
    token_tiles = (m + mma_n - 1) // mma_n
    device = _torch.cuda.current_device()
    sm_count = _torch.cuda.get_device_properties(device).multi_processor_count
    clusters_64 = (n + 63) // 64 * token_tiles
    clusters_128 = (n + 127) // 128 * token_tiles
    if k > 2 * _CTA_K and clusters_64 > sm_count and clusters_128 <= sm_count:
        mma_m = 128
        clusters = clusters_128
    else:
        mma_m = 64
        clusters = clusters_64
    split_k = 1
    if k > 4 * _CTA_K:
        split_k = next(
            (
                s
                for s in reversed(_SUPPORTED_SPLIT_K[1:])
                if (k // _CTA_K) % s == 0
                and clusters <= _max_active_clusters(device, s)
            ),
            1,
        )
    tactic = SplitKTactic(mma_m, mma_n, split_k, _MIN_AB_STAGES)
    max_stages = min(
        _max_ab_stages_for(tactic, _smem_capacity_bytes(device)),
        _DEFAULT_MAX_AB_STAGES,
    )
    min_stages = _MIN_AB_STAGES if k == _CTA_K else _DEFAULT_MIN_AB_STAGES
    ab_stages = (
        _MIN_AB_STAGES
        if k == _CTA_K
        else _DEFAULT_MIN_AB_STAGES
        if k <= 2 * _CTA_K and m > 8
        else min(max_stages, 6)
        if k <= 4 * _CTA_K
        else max_stages
    )
    k_tiles_per_rank = k // _CTA_K // split_k
    tactic = dataclasses.replace(
        tactic,
        ab_stages=max(min_stages, min(ab_stages, k_tiles_per_rank)),
    )
    validate_tactic(tactic, m, n, k)
    return tactic


__all__ = [
    "SplitKTactic",
    "autotune_tactics",
    "default_tactic",
    "run_splitk_dense",
    "run_splitk_dense_peer_store",
]


@dsl_user_op
def _map_shared_rank(
    smem_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> "Int32":
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: "cute.Pointer",
    mbar_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(
                smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(
                mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbarrier_wait_acquire_cluster(
    mbar_ptr: "cute.Pointer",
    phase: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """``cute.arch.mbarrier_wait`` with ``.acquire.cluster`` semantics.

    The peers' ``st.async`` complete-tx operations release at cluster scope; the
    default ``.acquire.cta`` wait does not synchronize with other CTAs' threads.
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "P1, [$0], $1, 10000000;\n\t"
        "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around an mbarrier hand-off of
    tcgen05 work (PTX ISA canonical tcgen05 synchronization patterns)."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        arch: str = "sm_100",
        peer_store: LamportPeerStoreConfig | None = None,
    ) -> None:
        self.peer_store = peer_store
        self.acc_dtype = cutlass.Float32
        self.arch = arch
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = has_bias

        self.threads_per_cta = 256
        self.epilog_threads = _EPILOG_THREADS
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(
                f"CTA tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                f"{values_per_thread} "
                "values per epilogue thread; remote stores require a multiple of 4"
            )
        # Per owner rank: the (first, count) chunks it reduces and stores.
        self.owner_chunks = _owner_chunks(tactic)
        self.reduce_owners = len(self.owner_chunks)
        # Compact dynamic SMEM sizing lets multiple CTAs share an SM when the
        # pipeline and mailbox fit well under per-CTA capacity.
        self.launch_smem_bytes = _smem_bytes(
            tactic, tactic.ab_stages, reduce_scatter=True
        )

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        stream: _cuda.CUstream,
        peer_args=None,
    ):
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(a, b, c, bias, peer_args).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.launch_smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        peer_args,
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(
                    (self.split_k - 1)
                    * self.epilog_threads
                    * _CHUNK_VALUES
                    * max(count for _, count in self.owner_chunks)
                ),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            # Dummy operands for the compile-time-elided reduction.
            mailbox = sA
            bar_reduce = bar_mma_epilog

        # None compiles the peer-store epilogue out.
        peer_store_operands = None
        if cutlass.const_expr(self.peer_store is not None):
            peer_store_operands = (sA, mC, bidx, n_idx, peer_args)

        if warp_idx == 0:
            # Lane i initializes stage i (stages <= 32).
            lane_idx = cute.arch.lane_idx()
            if lane_idx < stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, 2)
                cute.arch.mbarrier_init(bar_empty + lane_idx, 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)

                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores; the epilogue waits
            # on the cluster barrier while DMA/MMA proceed locally.
            cute.arch.cluster_arrive_relaxed()
        cute.arch.barrier()

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        # Warp 3 is idle; warps 4-7 run the epilogue.
        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                peer_store_operands=peer_store_operands,
                residue_mn=(
                    mC.layout.shape[0] - bidx * self.cta_m,
                    mC.layout.shape[1] - n_idx * self.cta_n,
                ),
            )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.peer_store is not None):
                # A pre-pushed consumer reads the epoch at launch: release it only after
                # this wait, once every earlier push-plane kernel has finished.
                cute.arch.barrier(
                    barrier_id=_PDL_TMEM_READY_BARRIER_ID,
                    number_of_threads=_PDL_TMEM_READY_THREADS,
                )
                cute.arch.griddepcontrol_launch_dependents()

        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(is_a and self.use_pdl and self.peer_store is None):
            cute.arch.barrier(
                barrier_id=_PDL_TMEM_READY_BARRIER_ID,
                number_of_threads=_PDL_TMEM_READY_THREADS,
            )
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not is_a and self.has_bias):
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _drain_producer(
        self,
        bar_empty,
        empty_phase: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        # Allocate the minimum power-of-two TMEM columns (>= 32) covering cta_n
        num_tmem_cols = max(32, 1 << (self.cta_n - 1).bit_length())
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        if cutlass.const_expr(self.use_pdl):
            # Ensure TMEM allocation completes before a PDL-triggered dependent
            # CTA can co-reside on this SM and claim TMEM columns.
            cute.arch.barrier_arrive(
                barrier_id=_PDL_TMEM_READY_BARRIER_ID,
                number_of_threads=_PDL_TMEM_READY_THREADS,
            )

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            _tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        # The release arrival must land in phase 1. Made while phase 0 is still
        # open, it counts toward phase 0, and the parity-1 wait can then pass
        # before the epilogue has read TMEM.
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    def _slot(self, slot, value_idx, share, epi_tid):
        # [slot][chunk][thread][4]: a warp's 16 B accesses are contiguous.
        return (
            (slot * (share // 4) + value_idx // 4) * self.epilog_threads + epi_tid
        ) * 4 + value_idx % 4

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        peer_store_operands=None,
        residue_mn=None,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        # mma_m 128: 32dp32b (one feature row per thread); mma_m 64: 16dp256bit.
        # Repetition as get_tmem_load_op picks it.
        tcgen05_copy = cute.nvgpu.tcgen05
        loads = self.cta_n if self.cta_m == 128 else self.cta_n // 8
        repeat = tcgen05_copy.Repetition(
            min(loads & -loads, 128 if self.cta_m == 128 else 32)
        )
        t2r_op = (
            tcgen05_copy.Ld32x32bOp(repeat=repeat)
            if self.cta_m == 128
            else tcgen05_copy.Ld16x256bOp(repeat=repeat)
        )
        tiled_copy_t2r = tcgen05_copy.make_tmem_copy(
            cute.make_copy_atom(t2r_op, self.acc_dtype), acc_view
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        if cutlass.const_expr(self.has_bias):
            bias_dtype = gBias_tile.element_type
            rBias = cute_ext.allocate(
                bias_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            if split_rank < self.reduce_owners:
                cute.arch.mbarrier_wait(bar_tma_epilog, 0)
                cute_ext.partition_and_copy(
                    cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                        tiled_copy_t2r,
                    ).get_slice(epi_tid),
                    cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                    rBias,
                )

        if cutlass.const_expr(self.split_k > 1):
            # Peer reduce mbarriers are ready before any cross-CTA store.
            cute.arch.cluster_wait()

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        owners = self.reduce_owners
        # A thread's chunks run over the tile's tokens in order, so an owner's chunk
        # range is a token range: tokens per chunk = tile tokens / chunks per thread
        # (8 at mma_m 64, 4 at mma_m 128). The peer store needs it as tokens.
        tokens_per_chunk = self.cta_n // (cute.size(rmem_layout) // _CHUNK_VALUES)
        if cutlass.const_expr(self.split_k > 1):
            assert (
                cute.size(rmem_layout)
                == (self.cta_m * self.cta_n) // self.epilog_threads
            )

            # Send to remote DSMEM: this rank's partials of every other owner's chunks.
            for owner in cutlass.range_constexpr(owners):
                first, count = self.owner_chunks[owner]
                if split_rank != owner:
                    slot = split_rank - 1
                    if split_rank < owner:
                        slot = split_rank
                    for c in cutlass.range_constexpr(count):
                        v = (first + c) * 4
                        _store_shared_remote_v4(
                            rAcc[v],
                            rAcc[v + 1],
                            rAcc[v + 2],
                            rAcc[v + 3],
                            mailbox.iterator
                            + self._slot(slot, c * 4, count * 4, epi_tid),
                            bar_reduce,
                            Int32(owner),
                        )
            # Wait + reduction (owner only): own partial + peer slots in rank order.
            for owner in cutlass.range_constexpr(owners):
                first, count = self.owner_chunks[owner]
                values = count * _CHUNK_VALUES
                if split_rank == owner:
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_reduce,
                            (self.split_k - 1)
                            * self.epilog_threads
                            * values
                            * _FP32_BYTES,
                        )
                    _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                    for i in cutlass.range_constexpr(0, values, 2):
                        v = first * _CHUNK_VALUES + i
                        for slot in cutlass.range_constexpr(self.split_k - 1):
                            p = self._slot(slot, i, values, epi_tid)
                            rAcc[v], rAcc[v + 1] = cute.arch.add_packed_f32x2(
                                (rAcc[v], rAcc[v + 1]), (mailbox[p], mailbox[p + 1])
                            )

        if split_rank < owners:
            if cutlass.const_expr(self.peer_store is not None):
                sA, mC, bidx, n_idx, peer_args = peer_store_operands
                assert self.cta_n <= self.cta_k  # the tile fits in one A stage
            # Single owner: convert and store the full tile directly.
            if cutlass.const_expr(owners == 1):
                if cutlass.const_expr(self.has_bias):
                    rAcc.store(rAcc.load() + rBias.load().to(self.acc_dtype))
                rD.store(rAcc.load().to(c_dtype))
                if cutlass.const_expr(self.peer_store is None):
                    # Preserve TMEM coordinates; the copy predicates output tails.
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])
                else:
                    store_tile_to_peers(
                        bind_peer_store_args(self.peer_store, peer_args),
                        rD,
                        tiled_copy_t2r,
                        epi_tid,
                        d_layout,
                        self.acc_dtype,
                        sA,
                        mC,
                        bidx,
                        n_idx,
                        self.cta_m,
                        self.cta_n,
                        token_begin=0,
                        tokens=self.cta_n,
                    )
            else:
                # Multiple owners: convert and store only this owner's chunk slice.
                if cutlass.const_expr(self.peer_store is None):
                    gD = thr_t2r.partition_D(gD_epi[None, None, 0, 0])
                    cD = thr_t2r.partition_D(cute.make_identity_tensor(epi_tile))
                # Store this owner's chunks. New names: split 1 elides the reduce
                # loops, so first/count are unbound there.
                for store_owner in cutlass.range_constexpr(owners):
                    store_first, store_count = self.owner_chunks[store_owner]
                    if split_rank == store_owner:
                        for i in cutlass.range_constexpr(store_count * _CHUNK_VALUES):
                            v = store_first * _CHUNK_VALUES + i
                            val = rAcc[v]
                            if cutlass.const_expr(self.has_bias):
                                val = val + rBias[v].to(self.acc_dtype)
                            rD[v] = val.to(c_dtype)
                        if cutlass.const_expr(self.peer_store is None):
                            # TMEM coordinates, predicated on the output tails.
                            for i in cutlass.range_constexpr(
                                store_count * _CHUNK_VALUES
                            ):
                                v = store_first * _CHUNK_VALUES + i
                                if cute.elem_less(cD[v], residue_mn):
                                    gD[v] = rD[v]
                        else:
                            store_tile_to_peers(
                                bind_peer_store_args(self.peer_store, peer_args),
                                rD,
                                tiled_copy_t2r,
                                epi_tid,
                                d_layout,
                                self.acc_dtype,
                                sA,
                                mC,
                                bidx,
                                n_idx,
                                self.cta_m,
                                self.cta_n,
                                token_begin=store_first * tokens_per_chunk,
                                tokens=store_count * tokens_per_chunk,
                            )

        # The reduction mbarrier covers remote stores; no cluster barrier needed.


import torch as _torch

_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)
# Peer-store kernels keyed without addresses; functools.cache would key on the launch arguments.
_PEER_STORE_KERNELS: dict = {}


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
    peer_args=None,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        stream,
        peer_args,
    )


@cute.experimental.jit
def _bmm_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    bias: cute.Tensor,
    stream: _cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        cute.make_tensor(bias.iterator, cute.select(bias.layout, mode=[1, 2, 0])),
        stream,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(
        tensor.detach(), assumed_align=assumed_align
    ).mark_layout_dynamic(leading_dim=leading_dim)


def _detect_leading_dim(tensor: _torch.Tensor) -> int:
    # Ignore synthetic batch dim 0 and prefer a non-degenerate (extent > 1)
    # stride-1 dimension when a size-1 axis also carries stride 1.
    fallback = None
    for dim in range(1, tensor.ndim):
        if tensor.stride(dim) == 1:
            if tensor.shape[dim] > 1:
                return dim
            if fallback is None:
                fallback = dim
    if fallback is not None:
        return fallback
    raise ValueError("tensor has no stride-1 dimension")


def _swapped_tensors(
    a: _torch.Tensor, b: _torch.Tensor, out: _torch.Tensor
) -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """Return swapped 3D views ``(b^T, a^T, out^T)`` with canonical size-1 strides.

    PyTorch leaves the stride of a size-1 dimension unconstrained (for example,
    a ``(K, 1)`` row-major ``b`` or ``(1, K)`` column-major ``a`` has stride
    ``(1, 1)``). Canonicalizing size-1 axes yields zero-copy PyTorch views with
    unambiguous leading-dim detection (and aligned PyTorch outer strides) before
    ``from_dlpack`` pins the leading dimension.
    """
    m, k = a.shape
    n = b.shape[1]
    if m == 1 and k > 1 and a.stride(1) == 1 and a.stride(0) != k:
        a = a.detach().as_strided((1, k), (k, 1), a.storage_offset())
    if n == 1 and k > 1 and b.stride(0) == 1 and b.stride(1) != k:
        b = b.detach().as_strided((k, 1), (1, k), b.storage_offset())
    if m == 1 and n == 1 and out.stride() != (1, 1):
        out = out.detach().as_strided((1, 1), (1, 1), out.storage_offset())
    elif m == 1 and n > 1 and out.stride(1) == 1 and out.stride(0) != n:
        out = out.detach().as_strided((1, n), (n, 1), out.storage_offset())
    elif n == 1 and m > 1 and out.stride(0) == 1 and out.stride(1) != m:
        out = out.detach().as_strided((m, 1), (1, m), out.storage_offset())
    return (
        b.unsqueeze(0).transpose(-2, -1),
        a.unsqueeze(0).transpose(-2, -1),
        out.unsqueeze(0).transpose(-2, -1),
    )


_CUTLASS_DTYPES = {_torch.bfloat16: cutlass.BFloat16, _torch.float16: cutlass.Float16}


def _make_layout_tensor(
    shape: tuple[int, ...], dtype: _torch.dtype, leading_dim: int
) -> _torch.Tensor:
    """A CUDA tensor of `shape` whose `leading_dim` is contiguous (used by
    flashinfer.experimental.hc_sum_sm100)."""
    permutation = [dim for dim in range(len(shape)) if dim != leading_dim] + [
        leading_dim
    ]
    return _torch.empty(
        tuple(shape[dim] for dim in permutation), dtype=dtype, device="cuda"
    ).permute([permutation.index(dim) for dim in range(len(shape))])


def _make_compile_repr_tensors(
    dtype: _torch.dtype,
    has_bias: bool,
    a_leading: int,
    b_leading: int,
    c_leading: int,
):
    """Fake swapped ``A``, ``B``, ``C`` (and bias) with the runtime layouts.

    They match what ``_to_cute_swap`` builds from the runtime tensors (every
    extent and the non-unit strides dynamic, the leading dim stride 1, 32-byte
    aligned; the bias broadcast with strides (0, 1, 0)) without allocating
    device memory.
    """
    element = _CUTLASS_DTYPES[dtype]

    def extents():
        return tuple(cute.sym_int() for _ in range(3))

    tensors = tuple(
        make_fake_tensor(
            element,
            extents(),
            tuple(1 if dim == leading else cute.sym_int(width=64) for dim in range(3)),
            assumed_align=32,
        )
        for leading in (a_leading, b_leading, c_leading)
    )
    if not has_bias:
        return (*tensors, None)
    return (*tensors, make_fake_tensor(element, extents(), (0, 1, 0), assumed_align=2))


def _to_cute_swap(a, b, out, bias):
    tensors = _swapped_tensors(a, b, out)
    leading_dims = tuple(_detect_leading_dim(tensor) for tensor in tensors)
    return (
        *(
            _from_dlpack_dynamic(tensor, leading_dim)
            for tensor, leading_dim in zip(tensors, leading_dims, strict=True)
        ),
        _from_dlpack_dynamic(
            bias.as_strided(size=tensors[2].shape, stride=(0, 1, 0)), 1, 2
        )
        if bias is not None
        else None,
        leading_dims,
    )


#: On-disk module of the compiled kernels (see ``flashinfer.jit.cute_dsl_core``).
_DISK_MODULE = "bf16_gemm_splitk"


def _disk_kernel_name(
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    arch: str,
) -> str:
    """On-disk name covering every compile parameter; M, N and K are dynamic."""
    return (
        f"{str(dtype).removeprefix('torch.')}_{arch}_mma{tactic.mma_m}x{tactic.mma_n}"
        f"_sk{tactic.split_k}_st{tactic.ab_stages}_pdl{int(use_pdl)}"
        f"_bias{int(has_bias)}_ld{''.join(map(str, leading_dims))}"
    )


def _make_compile_fn(
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    arch: str,
):
    from cutlass.cutlass_dsl.cutlass import CuteExperimentalDSL

    from ...jit.cute_dsl_core import _require_cute_dsl_compile_target

    def compile_fn():
        _require_cute_dsl_compile_target(CuteExperimentalDSL._get_dsl().envar)
        compile_tensors = _make_compile_repr_tensors(dtype, has_bias, *leading_dims)
        return cute_ext.compile(
            _bmm_bias if has_bias else _bmm_no_bias,
            SplitKDenseGemmKernel(
                tactic=tactic,
                use_pdl=use_pdl,
                has_bias=has_bias,
                arch=arch,
            ),
            *(compile_tensors if has_bias else compile_tensors[:3]),
            make_fake_stream(),
        )

    return compile_fn


def _cache_key_files() -> tuple[str, ...]:
    # The kernel reuses helpers of the warp split-K module, whose key files
    # include the precompile module.
    from . import dense_bf16_gemm_warp_splitk

    return (__file__, *dense_bf16_gemm_warp_splitk._cache_key_files())


def _leading_dims(a: _torch.Tensor, b: _torch.Tensor, out: _torch.Tensor):
    """Leading dims of the swapped operands, as ``_to_cute_swap`` computes them."""
    return tuple(_detect_leading_dim(tensor) for tensor in _swapped_tensors(a, b, out))


@functools.cache
def _get_compiled_splitk_kernel(
    device_index: int,
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
):
    if dtype not in _SUPPORTED_TORCH_DTYPES:
        raise ValueError(
            f"split-K dense GEMM supports {_SUPPORTED_TORCH_DTYPES}; got {dtype}"
        )

    from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    # The on-disk module directory and its metadata name the current device's arch.
    arch = _arch(device_index)
    with _torch.cuda.device(device_index):
        return build_and_load_cute_dsl_kernel(
            _DISK_MODULE,
            _disk_kernel_name(dtype, tactic, use_pdl, has_bias, leading_dims, arch),
            _make_compile_fn(dtype, tactic, use_pdl, has_bias, leading_dims, arch),
            extra_key_files=_cache_key_files(),
            enable_tvm_ffi=False,
        )


def _validate_runtime_tensors(a, b, bias, out) -> tuple[int, int, int]:
    tensors = (a, b, out) + ((bias,) if bias is not None else ())
    if any(not isinstance(tensor, _torch.Tensor) for tensor in tensors):
        raise ValueError("a, b, out, and bias must be torch tensors")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("split-K dense GEMM accepts only 2D tensors")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if a.dtype not in _SUPPORTED_TORCH_DTYPES or any(
        tensor.dtype != a.dtype for tensor in tensors
    ):
        raise ValueError("a, b, out, and bias must share BF16 or FP16 dtype")
    if any(
        not (tensor.is_contiguous() or tensor.t().is_contiguous())
        for tensor in (a, b, out)
    ):
        raise ValueError(
            "a, b, and out must be dense row-major or column-major matrices"
        )
    if any(tensor.data_ptr() % 32 for tensor in (a, b, out)):
        raise ValueError("a, b, and out must be 32-byte aligned")

    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(
            f"incompatible shapes: a is {tuple(a.shape)}, b is {tuple(b.shape)}"
        )
    n = b.shape[1]
    if out.shape != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    if bias is not None and (
        bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()
    ):
        raise ValueError(
            f"bias must be contiguous with shape {(n,)}, "
            f"got shape {tuple(bias.shape)} and stride {bias.stride()}"
        )
    # TMA loads require 16-byte-aligned outer strides: K is always a multiple of
    # 128 (256 B), whereas pure column-major a (stride=(1, M)) and pure row-major
    # b (stride=(N, 1)) step along K by M or N elements respectively.
    if not a.is_contiguous() and (
        a.stride(1) * a.element_size() % _TMA_STRIDE_ALIGN_BYTES
    ):
        align_elems = _TMA_STRIDE_ALIGN_BYTES // a.element_size()
        raise ValueError(
            f"column-major a requires a {_TMA_STRIDE_ALIGN_BYTES}-byte-aligned "
            f"outer stride (M divisible by {align_elems}), "
            f"got shape {tuple(a.shape)} and stride {a.stride()}"
        )
    if not b.t().is_contiguous() and (
        b.stride(0) * b.element_size() % _TMA_STRIDE_ALIGN_BYTES
    ):
        align_elems = _TMA_STRIDE_ALIGN_BYTES // b.element_size()
        raise ValueError(
            f"row-major b requires a {_TMA_STRIDE_ALIGN_BYTES}-byte-aligned "
            f"outer stride (N divisible by {align_elems}), "
            f"got shape {tuple(b.shape)} and stride {b.stride()}"
        )

    return m, n, k


def run_splitk_dense(
    a,
    b,
    bias,
    out,
    pdl: bool,
    tactic: SplitKTactic,
):
    """Run ``A[M,K] @ B[K,N]`` on dense row- or column-major BF16/FP16 tensors.

    Row-major ``a`` supports any ``1 <= M <= 256`` and column-major ``b``
    supports any ``N >= 1``. Pure column-major ``a`` (``M > 1``) and pure
    row-major ``b`` (``N > 1``) require 16-byte-aligned TMA outer strides
    (``M % 8 == 0`` and ``N % 8 == 0`` respectively). ``out`` may be dense
    row-major or column-major.
    """
    validate_tactic(
        tactic,
        *_validate_runtime_tensors(a, b, bias, out),
        smem_capacity=_smem_capacity_bytes(a.get_device()),
    )
    has_bias = bias is not None
    with _torch.cuda.device(a.device):
        tensors = _to_cute_swap(a, b, out, bias)
        compiled = _get_compiled_splitk_kernel(
            device_index=a.get_device(),
            dtype=a.dtype,
            tactic=tactic,
            use_pdl=pdl,
            has_bias=has_bias,
            leading_dims=tensors[4],
        )
        compiled(
            *(tensors[:4] if has_bias else tensors[:3]),
            _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream),
        )
    return out


def run_splitk_dense_peer_store(
    a,
    b,
    out,
    tactic: SplitKTactic,
    *,
    peer_ptrs=None,
    multicast_ptr=None,
    epoch_ptr: int,
    slot_bytes: int,
    rank: int,
    world_size: int,
    layout: str = "broadcast",
    pdl: bool = True,
) -> None:
    """``run_splitk_dense`` (BF16, no bias) storing into peer buffers (``LamportPeerStoreConfig``); ``out`` is not written."""
    m, n, k = _validate_runtime_tensors(a, b, None, out)
    smem_capacity = _smem_capacity_bytes(a.get_device())
    validate_tactic(tactic, m, n, k, smem_capacity=smem_capacity)
    if a.dtype != _torch.bfloat16:
        raise ValueError("split-K peer store supports bfloat16 only")
    # The epilogue stages the tile for a row-major output.
    if not out.is_contiguous():
        raise ValueError("split-K peer store needs a row-major out")
    # The peer-store epilogue stores 16 B chunks (8 features), predicated against N.
    if n % 8:
        raise ValueError(f"N={n} must be a multiple of 8")
    peer_store = make_lamport_peer_store_config(
        peer_ptrs=peer_ptrs,
        multicast_ptr=multicast_ptr,
        epoch_ptr=epoch_ptr,
        slot_bytes=slot_bytes,
        rank=rank,
        world_size=world_size,
        layout=layout,
        m=m,
        n=n,
    )
    peer_store, peer_args = split_peer_store_config(peer_store)
    with _torch.cuda.device(a.device):
        tensors = _to_cute_swap(a, b, out, None)
        stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
        args = (*tensors[:3], stream, peer_args)
        key = (a.get_device(), tactic, pdl, tensors[4], peer_store)
        if key not in _PEER_STORE_KERNELS:
            kernel = SplitKDenseGemmKernel(
                tactic=tactic,
                use_pdl=pdl,
                has_bias=False,
                arch=_arch(a.get_device()),
                peer_store=peer_store,
            )
            _PEER_STORE_KERNELS[key] = cute_ext.compile(_bmm_no_bias, kernel, *args)
        _PEER_STORE_KERNELS[key](*args)
