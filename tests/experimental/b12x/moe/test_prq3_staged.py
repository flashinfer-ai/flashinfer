"""P3 (PRQ3) staged phase kernels (nvfp4_phase1/2 set_prq3): CPU models and GPU checks.

The CPU models copy the index arithmetic of stage_prq3_seed_window,
prq3_b_fragments, and prq3_seed_addr (prq_staging.py) and the K-loop schedule
of _prq2_k_loop.  They check, for every case, that each cp.async is 16-byte
aligned, stays inside the seed and scale planes, and copies a chunk of one
aligned memory window that holds a byte of its row; that every byte a fragment
load reads was copied by the window it expects and landed before the read; that
no slot is refilled while a read still needs it; that the decoded B words and
scales equal the P3 codec reference; and that the ring bound is tight.  The GPU
tests compare the staged phases (N 256-512) with the NVFP4 control.
"""

import itertools

import pytest
import torch

from b12x._lib.prq_codec import P3, expand_words, pack_p3_seeds
from tests.experimental.b12x.moe.prq2_validation import drop_cached_expert_views  # noqa: F401

SLICE = 24  # P3 seed bytes per row and K64 slice (P3.seed_bytes(64))
SCALE_ROW = 8  # two aligned scale words per row and slot
M32 = 0xFFFFFFFF
# prq_staging.PRQ3_SHARED_LIMIT: the gated P2 phase 1 layout (4 A stages of M64,
# two halves of two 64-byte-line slots), which runs two CTAs per SM.
SHARED_LIMIT = 4 * 64 * 36 + 2 * 2 * (128 * 64 + 128 * SCALE_ROW)


def seed_area(chunks):
    return 128 * 16 * chunks


def slot_bytes(chunks):
    """prq_staging.prq2_slot_bytes."""
    return seed_area(chunks) + 128 * SCALE_ROW


def slot_offset(row, chunk, chunks):
    """prq_staging.prq2_slot_offset."""
    return row * 16 * chunks + ((chunk ^ ((row // (8 // chunks)) & (chunks - 1))) << 4)


def row_shift(row, units, chunks):
    """prq_staging.prq3_row_shift."""
    return (row * units * SLICE) & (16 * chunks - 1)


def window_count(units, chunks):
    """prq_staging.prq3_window_count."""
    row_bytes = units * SLICE
    lowbit = min(row_bytes & -row_bytes, 16 * chunks)
    return (row_bytes + 32 * chunks - 1 - lowbit) // (16 * chunks)


def freed(k64, chunks):
    """prq_staging.prq3_freed_windows."""
    return k64 * SLICE // (16 * chunks)


def issues(k64, chunks):
    """_prq2_k_loop P3 issue test: freed * window > 24 (k - 1)."""
    return freed(k64, chunks) * 16 * chunks > (k64 - 1) * SLICE


def max_ring(units, slots, chunks):
    """prq_staging.prq3_max_ring."""
    window = 16 * chunks
    row_bytes = SLICE * units
    max_shift = window - min(row_bytes & -row_bytes, window)
    windows = (row_bytes + max_shift + window - 1) // window
    issued = {}
    for k in range(units):
        if k == 0 or freed(k, chunks) > freed(k - 1, chunks):
            issued.setdefault(freed(k, chunks) + slots - 1, k)
    ring = units + 1
    for block in range(slots - 1, windows):
        if block not in issued:
            return 0
        ring = min(
            ring, max(window * block - max_shift, 0) // SLICE - issued[block] + 1
        )
    return ring


def pipeline(units, gated, stage_bytes, stages, slots):
    """prq_staging.prq3_pipeline."""
    chunks = 2 if gated else 4
    halves = 2 if gated else 1
    for n in (slots + 1, slots):
        ring = max_ring(units, n, chunks)
        n_stages = min(stages, ring)
        if (
            n_stages >= 2
            and n_stages * stage_bytes + halves * n * slot_bytes(chunks) <= SHARED_LIMIT
        ):
            return chunks, n, n_stages, ring
    raise ValueError("no P3 staged layout")


def stage_window(
    plane, scales, slot, row_base, units, groups, group_units, row_limit, block, chunks
):
    """Model of stage_prq3_seed_window: (dst, bytes) copies; checks alignment and bounds."""
    window = 16 * chunks
    row_bytes = units * SLICE
    copies = []
    for tid in range(128):
        for i in range(chunks):
            idx = tid + i * 128
            row, chunk = idx // chunks, idx % chunks
            shift = row_shift(row, units, chunks)
            # The task row base keeps the window grid: the local shift is the
            # absolute one.
            assert ((row_base + row) * row_bytes) % window == shift
            byte = block * window + chunk * 16 - shift
            if not (byte > -16 and byte < row_bytes and row < row_limit):
                continue
            assert byte % 8 == 0
            src = (row_base + row) * row_bytes + byte
            assert src % 16 == 0 and 0 <= src and src + 16 <= len(plane), (
                src,
                len(plane),
            )
            # One aligned window of the row: window `block` after the row's first.
            assert src // window == (row_base + row) * row_bytes // window + block
            # The chunk holds a byte of its row.
            assert (
                src < (row_base + row + 1) * row_bytes
                and src + 16 > (row_base + row) * row_bytes
            )
            dst = slot + slot_offset(row, chunk, chunks)
            assert slot <= dst and dst + 16 <= slot + seed_area(chunks)
            copies.append((dst, plane[src : src + 16]))
        start = block * window - row_shift(tid, units, chunks)
        first_byte, last_byte = max(start, 0), min(start + window, row_bytes) - 1
        first = first_byte // (SLICE * group_units)
        needed = last_byte // (SLICE * group_units) - first + 1
        byte = (row_base + tid) * groups + first
        base = slot + seed_area(chunks) + tid * SCALE_ROW
        if last_byte >= first_byte and tid < row_limit:
            assert (byte & 3) + needed <= SCALE_ROW
            words = [byte >> 2] + ([(byte >> 2) + 1] if (byte & 3) + needed > 4 else [])
            for j, w in enumerate(words):
                assert 0 <= 4 * w and 4 * w + 4 <= len(scales)
                copies.append((base + 4 * j, scales[4 * w : 4 * w + 4]))
    return copies


def seed_addr(slots, chunks, row, byte):
    """prq_staging.prq3_seed_addr (slots_base 0): (address, window)."""
    assert byte >= 0
    window = byte // (16 * chunks)
    addr = (window % slots) * slot_bytes(chunks) + slot_offset(
        row, (byte >> 4) & (chunks - 1), chunks
    )
    return addr + (byte & 15), window


def u32(buf, tags, slots, chunks, row, byte, k64):
    addr, want = seed_addr(slots, chunks, row, byte)
    out = 0
    for j in range(4):
        tag = tags[addr + j]
        assert tag is not None, f"byte {addr + j} never copied"
        block, landed = tag
        assert block == want, f"slot holds window {block}, read wants {want}"
        assert landed <= k64, f"window {block} lands at slice {landed}, read at {k64}"
        out |= buf[addr + j] << (8 * j)
    return out


def b_fragments(buf, tags, slots, units, groups, group_units, row_limit, k64, chunks):
    """Model of prq3_b_fragments: {(row, word): (container, scale byte)} for all lanes."""
    window_bytes = 16 * chunks
    out = {}
    for warp, g, lane in itertools.product(range(4), range(4), range(32)):
        q, c = lane >> 2, lane & 3
        lo_byte = ((c * 3) >> 2) << 2
        hi_byte = (1 + (c >> 1)) << 2
        shift = (c * 24) & 31
        b_row = 8 * (warp * 4 + g) + q
        rshift = row_shift(b_row, units, chunks)
        start = rshift + k64 * SLICE
        window = start // window_bytes
        first = max(window * window_bytes - rshift, 0) // (SLICE * group_units)
        scale_byte = ((b_row * groups + first) & 3) + (k64 // group_units - first)
        assert 0 <= scale_byte < SCALE_ROW
        scale_addr = (
            (window % slots) * slot_bytes(chunks)
            + seed_area(chunks)
            + b_row * SCALE_ROW
            + scale_byte
        )
        if b_row >= row_limit:
            continue  # zero scale; the kernel's seed loads are discarded
        assert tags[scale_addr] is not None and tags[scale_addr][0] == window
        assert tags[scale_addr][1] <= k64, (
            f"scale lands at slice {tags[scale_addr][1]}, read at {k64}"
        )
        scale = buf[scale_addr]
        for h, word in ((0, c), (1, c + 4)):
            base = start + 12 * h
            lo = u32(buf, tags, slots, chunks, b_row, base + lo_byte, k64)
            hi = u32(buf, tags, slots, chunks, b_row, base + hi_byte, k64)
            container = ((lo | (hi << 32)) >> shift) & M32  # shf.r.wrap
            out[(b_row, word)] = (container & 0xFFFFFF, scale)
    return out


def run_model(units, group_units, slots, ring, row_base, row_limit, chunks, seed=0):
    """Simulate the _prq2_k_loop schedule of one 128-row task and check every read."""
    groups = units // group_units
    rows = row_base + 256  # one task plus slack rows after it
    gen = torch.Generator().manual_seed(seed)
    seeds = torch.randint(
        0, 4096, (rows, units * 16), generator=gen
    )  # 4 weights per seed
    plane_t = pack_p3_seeds(seeds)
    assert plane_t.shape[-1] * 4 == P3.seed_bytes(64 * units)
    plane = plane_t.contiguous().view(torch.uint8).flatten().tolist()
    assert len(plane) % (16 * chunks) == 0  # the plane ends on a window
    scales = torch.randint(0, 256, (rows * groups,), generator=gen).tolist()
    words = expand_words(P3, plane_t)  # [rows, K/8] reference B words
    buf = [0] * (slots * slot_bytes(chunks))
    tags = [None] * (slots * slot_bytes(chunks))
    num_windows = window_count(units, chunks)

    def issue(block, landed):
        slot = (block % slots) * slot_bytes(chunks)
        for j in range(slot_bytes(chunks)):
            tags[slot + j] = None
        for dst, data in stage_window(
            plane,
            scales,
            slot,
            row_base,
            units,
            groups,
            group_units,
            row_limit,
            block,
            chunks,
        ):
            for j, v in enumerate(data):
                buf[dst + j] = v
                tags[dst + j] = (block, landed)

    for b in range(slots - 1):
        if b < num_windows:
            issue(b, 0)  # joins the cp.async group of A slice 0
    checked = 0
    for k64 in range(units):
        if issues(k64, chunks):
            nxt = freed(k64, chunks) + slots - 1
            if nxt < num_windows:
                issue(nxt, k64 + ring - 1)  # joins the group of A slice k64 + ring - 1
        frags = b_fragments(
            buf, tags, slots, units, groups, group_units, row_limit, k64, chunks
        )
        for (r, w), (container, scale) in frags.items():
            word = 8 * k64 + w
            seed_lo = container & 4095
            seed_hi = (container >> 12) & 4095
            even = (seed_lo * 1664525 + 1013904223) & 0xFFFF
            odd = (seed_hi * 1664525 + 1013904223) & 0xFFFF
            assert even | (odd << 16) == int(words[row_base + r, word]), (r, k64, w)
            assert scale == scales[(row_base + r) * groups + (k64 // group_units)], (
                r,
                k64,
            )
            checked += 1
    assert checked == min(row_limit, 128) * units * 8
    return checked


# (units = K/64, group_units): G128 at even and odd K128 counts (Nemotron-H 1024, E512/I2688
# 4096 and 2688, Flash 640, Gemma 2816) and FC2 G64 at odd and even I/64 (Gemma 704).
SHAPES = [(u, 2) for u in (2, 4, 6, 10, 12, 16, 22, 42, 44, 64)]
SHAPES += [(u, 1) for u in (1, 2, 3, 5, 11, 12, 21)]
ROWS = ((0, 128), (128, 128), (256, 64), (128 + 704, 64))


def _model_cases():
    cases = []
    for (units, gu), chunks, slots in itertools.product(SHAPES, (2, 4), (3, 4)):
        # The slot refills do not depend on the ring; a shallower ring only lands
        # blocks earlier.  So ring 2 and the bound cover every ring in between.
        top = max_ring(units, slots, chunks)
        for ring in sorted({2, top}):
            if ring < 2:
                continue
            for row_base, row_limit in ROWS:
                if (row_base * (units // gu)) % 4:
                    continue  # host check: scale words aligned
                cases.append((units, gu, slots, ring, row_base, row_limit, chunks))
    return cases


MODEL_CASES = _model_cases()


@pytest.mark.parametrize(
    "units,group_units,slots,ring,row_base,row_limit,chunks", MODEL_CASES
)
def test_p3_staging_ring_and_decode_model(
    units, group_units, slots, ring, row_base, row_limit, chunks
):
    run_model(units, group_units, slots, ring, row_base, row_limit, chunks)


@pytest.mark.parametrize("units,group_units", SHAPES)
@pytest.mark.parametrize("chunks,slots", [(4, 3), (4, 4), (2, 3), (2, 4)])
def test_p3_model_rejects_a_ring_too_deep(units, group_units, chunks, slots):
    """The ring bound is tight: one stage more reads a window before it lands."""
    top = max_ring(units, slots, chunks)
    if top > units:
        pytest.skip("every window is staged before the loop")
    with pytest.raises(AssertionError, match="lands at slice"):
        run_model(units, group_units, slots, max(top, 1) + 1, 0, 128, chunks)


def test_p3_issue_test_matches_the_freed_count():
    for chunks, k in itertools.product((2, 4), range(200)):
        assert issues(k, chunks) == (k == 0 or freed(k, chunks) > freed(k - 1, chunks))


def test_p3_byte_counts_use_the_codec():
    assert SLICE == P3.seed_bytes(64) and P3.seed_bytes(128) == 48
    assert P3.seed_bytes(704) == 11 * SLICE  # Gemma 4 FC2 rows: 8-byte row starts
    # Fake B tensor seed extents (int32 words per row): 3K/32.
    for k in (640, 704, 1024, 1536, 2688, 2816):
        assert 3 * k // 32 * 4 == P3.seed_bytes(k)


def _p2_pipeline(gated, tile_m):
    """prq_staging._prq2_pipeline."""
    return (4, 2, 4) if gated else (4, 3, 3 if tile_m == 128 else 4)


# (gated, tile_m, units): Gemma 4 phase 1 (K 2816), Nemotron-H phase 1 (K 1024,
# 4096), phase 2 at Nemotron-H 1536, E512/I2688 2688, Gemma 704 (G64) and 768.
LAYOUTS = [(True, 64, u) for u in (12, 22, 44)]
LAYOUTS += [(False, m, u) for m in (64, 128) for u in (11, 12, 16, 21, 22, 24, 42, 64)]


@pytest.mark.parametrize("gated,tile_m,units", LAYOUTS)
def test_p3_phase_shared_memory_fits_two_ctas(gated, tile_m, units):
    """set_prq3 layout: A ring (stages capped by the P3 ring bound) + seed slots fit
    the largest P2 phase layout (two CTAs per SM)."""
    _, slots, stages = _p2_pipeline(gated, tile_m)
    halves = 2 if gated else 1
    stage_bytes = tile_m * 36
    chunks, n, n_stages, ring = pipeline(units, gated, stage_bytes, stages, slots)
    assert 2 <= n_stages <= min(stages, ring)
    assert (
        n_stages * stage_bytes + halves * n * slot_bytes(chunks)
        <= SHARED_LIMIT
        <= 50 * 1024
    )
    # The short-tile ring (_prq2_k_loop for a_rows <= 32) never drops below 2.
    assert min(8, ring, n_stages * stage_bytes // (32 * 36)) >= 2


def test_p3_layout_choices():
    """The layouts N3 times: 64-byte windows with a 4th slot at M64, 32-byte windows
    in the gated phase 1; rings vs the 48-byte layout of c1bc64563 (in comments)."""
    assert pipeline(64, False, 64 * 36, 4, 3) == (
        4,
        4,
        4,
        8,
    )  # E512/I2688 phase 1 (was 5)
    assert pipeline(42, False, 64 * 36, 4, 3) == (
        4,
        4,
        4,
        6,
    )  # E512/I2688 phase 2 (was 5)
    assert pipeline(11, False, 64 * 36, 4, 3) == (4, 4, 4, 6)  # Gemma FC2 G64 (was 4)
    assert pipeline(44, True, 64 * 36, 4, 2) == (2, 3, 3, 3)  # Gemma phase 1 (was 3)
    assert pipeline(42, False, 128 * 36, 3, 3) == (4, 3, 3, 3)  # M128 phase 2 (was 5)


def test_phase_setters_keep_the_final_layout():
    """On a CuTe host: set_prq_w2s runs once, and a later K-parity call keeps the
    ring that FC2 G64 or an odd K64 count of P2 G32/G16 needs."""
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels import nvfp4_phase1 as p1
    from b12x.moe._shared.kernels import nvfp4_phase2 as p2

    for k in (
        p1.Nvfp4MaterializedPhase1Kernel(activation="relu2", prq2=True),
        p2.Nvfp4MaterializedPhase2Kernel(prq2=True),
    ):
        k.set_prq_w2s()
        shared = k.shared_bytes
        with pytest.raises(RuntimeError, match="set_prq_w2s"):
            k.set_prq_w2s()
        assert k.shared_bytes == shared
    for setup in (
        lambda k: k.set_prq2_fc2_g64(11),
        lambda k: k.set_prq2_small_groups(16, 11),
    ):
        k = p2.Nvfp4MaterializedPhase2Kernel(prq2=True)
        setup(k)
        ring = k.prq2_max_ring
        k.set_prq2_k_parity(odd=True)
        assert k.prq2_max_ring == ring and k.stages <= ring


def test_p3_constants_match_the_kernel():
    """On a CuTe host: the kernel helpers and set_prq3 layouts match the models."""
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels import nvfp4_phase1 as p1
    from b12x.moe._shared.kernels import prq_staging as ps
    from b12x.moe._shared.kernels import nvfp4_phase2 as p2

    assert ps.PRQ3_SLICE_BYTES == SLICE and ps.PRQ3_SHARED_LIMIT == SHARED_LIMIT
    for units, slots, chunks in itertools.product(range(1, 70), (2, 3, 4, 5), (2, 4)):
        assert ps.prq3_max_ring(units, slots, chunks) == max_ring(units, slots, chunks)
    for activation, units in itertools.product(
        ("relu2", "silu", "gelu_tanh"), (12, 16, 22, 44, 64)
    ):
        k = p1.Nvfp4MaterializedPhase1Kernel(activation=activation, prq2=True)
        p2_slots, p2_stages = k.prq2_slots, k.stages
        k.set_prq3(units)
        expect = pipeline(units, k.is_gated, k.stage_bytes, p2_stages, p2_slots)
        assert (k.prq3_chunks, k.prq2_slots, k.stages, k.prq2_max_ring) == expect
        assert (
            k.prq2_slot_bytes == slot_bytes(k.prq3_chunks)
            and k.shared_bytes <= SHARED_LIMIT
        )
    for units in (10, 11, 21, 42):
        k = p2.Nvfp4MaterializedPhase2Kernel(prq2=True)
        p2_slots, p2_stages = k.prq2_slots, k.stages
        k.set_prq3(units)
        if units % 2:
            k.set_prq2_fc2_g64(units)
        expect = pipeline(units, False, k.stage_bytes, p2_stages, p2_slots)
        assert (k.prq3_chunks, k.prq2_slots, k.stages, k.prq2_max_ring) == expect
        assert k.shared_bytes <= SHARED_LIMIT


# ---------------------------------------------------------------- GPU (SM12x) checks


def _require_gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cutlass")
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("P3 staged phases run on SM120/SM121")
    return device


def _plan(geometry, nonlinearity, w2_group=None):
    from b12x.moe import fused_moe as moe

    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(
            format="prq2",
            prq2_group_size=128,
            w13_layout="w13",
            prq_codec="p3",
            prq2_w2_group_size=w2_group,
        ),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity=nonlinearity,
            io_dtype=torch.bfloat16,
            a16_max_tokens=8,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


def _random_p3(e, n13, h, i, gen, device, w2_group=128):
    from b12x.moe import fused_moe as moe

    def seeds(rows, k):
        return pack_p3_seeds(
            torch.randint(0, 4096, (e, rows, k // 4), generator=gen)
        ).to(device)

    def scales(*shape):
        return (
            (torch.randn(*shape, generator=gen) * 0.02)
            .to(torch.float8_e4m3fn)
            .to(device)
        )

    return moe.PRQ2Weights(
        w13_seeds=seeds(n13, h).view(torch.uint8),
        w13_scales=scales(e, n13, h // 128),
        w2_seeds=seeds(h, i).view(torch.uint8),
        w2_scales=scales(e, h, i // w2_group),
    )


def _nvfp4_control(weights, geometry, activation, device):
    from b12x.moe import fused_moe as moe

    from .prq2_validation import expand_prq2_projection

    e, h, i = geometry
    up, up_sf = expand_prq2_projection(
        weights.w13_seeds, weights.w13_scales, codec="p3"
    )
    down, down_sf = expand_prq2_projection(
        weights.w2_seeds, weights.w2_scales, codec="p3"
    )
    one = torch.ones(1, dtype=torch.float32, device=device)
    packed = moe.PackedWeights(
        w13=up,
        w2=down,
        w13_block_scales=up_sf,
        w2_block_scales=down_sf,
        w13_global_scales=one.expand(e).contiguous(),
        w2_global_scales=one.expand(e).contiguous(),
        input_scale=one,
        intermediate_scale=one,
        immutable_input_scales=True,
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity=activation, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    return moe.prepare_weights(plan=plan, weights=packed)


def _routes(tokens, h, e, topk, gen, device):
    x = (torch.randn(tokens, h, generator=gen) * 0.125).bfloat16().to(device)
    ids = torch.stack([torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)])
    route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
        device
    )
    return x, ids.to(device=device, dtype=torch.int32), route_weights


# ReLU2 at Nemotron-H routed (FC2 K 2688 = 21 K128), GeGLU at Gemma 4 I 768.
GPU_CASES = [
    ((240, 1024, 1536), 9, "relu2"),
    ((512, 1024, 2688), 22, "relu2"),
    ((128, 2816, 768), 8, "gelu_tanh"),
]


@pytest.mark.parametrize("tokens", [256, 512])
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES)
def test_p3_staged_phases_match_the_nvfp4_control(geometry, topk, activation, tokens):
    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .prq2_validation import check_a4_equivalence
    from .test_prq2_hybrid import _run

    e, h, i = geometry
    gen = torch.Generator().manual_seed(3303)
    weights = _random_p3(e, (1 if activation == "relu2" else 2) * i, h, i, gen, device)
    experts = moe.prepare_weights(plan=_plan(geometry, activation), weights=weights)
    assert experts.plan._impl.w4a16_scale_format == "prq3_r128"
    control = _nvfp4_control(weights, geometry, activation, device)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    plan, actual = _run(experts, x, ids, route_weights)
    query = plan.variants[tokens].query if hasattr(plan, "variants") else plan.query
    assert query.quant_mode == "nvfp4"
    _, expected = _run(control, x, ids, route_weights)
    check_a4_equivalence(
        actual, expected, absolute_bound=_bf16_output_bound(expected.float())
    )


def _decoded_p3(seeds, scales):
    from b12x._lib.prq_codec import E2M1_VALUES

    words = expand_words(P3, seeds)
    shifts = 4 * torch.arange(8, device=seeds.device)
    codes = ((words[..., None] >> shifts) & 15).flatten(-2)
    values = torch.tensor(E2M1_VALUES, device=seeds.device)
    group = codes.shape[-1] // scales.shape[-1]
    return values[codes] * scales.float().repeat_interleave(group, dim=-1)


@pytest.mark.parametrize("tokens", [256, 512])
def test_p3_staged_gemma4_i_704_fc2_g64(tokens):
    """Gemma 4 at I 704 (phase 1 I tail, phase 2 FC2 G64 on 264-byte rows) against
    the FP32 A4 reference (the expanded NVFP4 control needs G128 and K % 128)."""
    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_prq2_a4_fused import _nvfp4

    from .test_prq2_hybrid import _run

    e, h, i, topk = 128, 2816, 704, 8
    gen = torch.Generator().manual_seed(7043)
    weights = _random_p3(e, 2 * i, h, i, gen, device, w2_group=64)
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), "gelu_tanh", w2_group=64), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == "prq3_r128_w2g64"
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    x = x * 4
    _, actual = _run(experts, x, ids, route_weights)
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        expected = torch.zeros(x.shape, dtype=torch.float32, device=device)
        xq = _nvfp4(x.float())
        for expert in ids.unique().tolist():
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            w13 = _decoded_p3(
                weights.w13_seeds[expert], weights.w13_scales[expert]
            ).double()
            w2 = _decoded_p3(
                weights.w2_seeds[expert], weights.w2_scales[expert]
            ).double()
            hid = (xq[rows].double() @ w13.T).float()
            act = torch.nn.functional.gelu(hid[:, i:], approximate="tanh") * hid[:, :i]
            y = (_nvfp4(act.bfloat16().float()).double() @ w2.T).float()
            expected.index_add_(0, rows, y * route_weights[rows, slots, None].float())
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    delta = (actual.float() - expected).norm() / expected.norm()
    assert torch.isfinite(actual).all()
    assert delta < 0.01, f"A4 relative L2={delta.item()} at N={tokens}"
    torch.testing.assert_close(
        actual.float(), expected, rtol=0.03, atol=float(expected.abs().max()) * 0.02
    )
