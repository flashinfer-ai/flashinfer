"""P3 G32/G16 (P3_B32 / P3_B16) A4 and A16: plan contracts, CPU models, GPU gates.

The staged phases keep the P3 seed windows (stage_prq3_seed_window) and also stage,
per row and window, the aligned scale words of the slices the window touches
(prq_staging.stage_prq3_seed_window_small_groups).  A fragment reads the scales
of slice k from the window that holds the slice's first byte and decodes one sign
per B word and one SFB byte per K16 block (prq3_b_fragments_small_groups).  The
CPU model below repeats that integer math and the _prq2_k_loop schedule, and
checks every decoded word and scale against the P3 codec.  The fused A4 loop and
the A16 route read the P2 G32/G16 scale words (W4A16GemmKernel prq2_rows_g16)
with the P3 seed decode.  GPU numerics are checked by the kernel gates on GB10.

Scope: the GPU gates run the Nemotron-H routed shapes (ReLU2).  Gated
experts (SiLU, GeGLU, Gemma 4 I 704) use the same kernels; their A16 decode was
checked once on GB10.  The CPU models stay general.
"""

import dataclasses
import itertools
import os

import pytest
import torch

from b12x._lib.prq_codec import E2M1_VALUES, P3, expand_words, pack_p3_seeds

from .test_prq3_staged import (
    SHARED_LIMIT,
    SLICE,
    M32,
    freed,
    issues,
    max_ring,
    row_shift,
    seed_area,
    slot_offset,
    window_count,
)
from tests.experimental.b12x.moe.prq2_validation import drop_cached_expert_views  # noqa: F401


# --- plan contracts ---------------------------------------------------------------


@pytest.mark.parametrize("group", [16, 32])
def test_p3_a4_plan_selects_the_small_group_row_format(group):
    activation = "relu2"
    from b12x.moe._shared.execution import make_moe_spec, plan_moe_weight_preparation

    specs = [
        make_moe_spec(
            quant_mode=q,
            source_format="prq2",
            activation=activation,
            io_dtype="bfloat16",
            w13_layout="w13",
            prq2_group_size=group,
        )
        for q in ("nvfp4", "w4a16")
    ]
    plan = plan_moe_weight_preparation(
        specs, num_experts=2, hidden_size=256, intermediate_size=256
    )
    assert (
        dataclasses.replace(plan, prq_codec="p3").w4a16_scale_format == f"prq3_r{group}"
    )
    assert plan.w4a16_scale_format == f"prq2_r{group}"  # P2 unchanged


def _public_plan(
    group, activation="relu2", geometry=(2, 256, 256), mode="a4", cutoff=8
):
    pytest.importorskip("cuda.bindings")  # b12x.moe.fused_moe imports the CUDA driver
    from b12x.moe import fused_moe as moe

    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(
            format="prq2", prq2_group_size=group, w13_layout="w13", prq_codec="p3"
        ),
        activation=moe.ActivationSpec(
            mode=mode,
            nonlinearity=activation,
            io_dtype=torch.bfloat16,
            a16_max_tokens=cutoff,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


@pytest.mark.parametrize("group", [16, 32])
def test_p3_public_plan_admits_small_groups_with_an_a16_cutoff(group):
    plan = _public_plan(group)._impl
    assert plan.w4a16_scale_format == f"prq3_r{group}" and plan.prq_codec == "p3"
    gemma = _public_plan(group, "gelu_tanh", (2, 2816, 704))._impl
    assert gemma.w4a16_scale_format == f"prq3_r{group}"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(group=64), "G128"),
        (dict(group=32, mode="a16", cutoff=0), "A4 mode"),
    ],
)
def test_p3_small_group_rejections_stay(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _public_plan(**kwargs)


# --- staged phases: copy, ring and decode model -------------------------------------


def scale_row_bytes(group, chunks):
    """prq_staging.prq3_small_group_row_bytes."""
    window = 16 * chunks
    slices = max((x + window - 1) // SLICE + 1 for x in (0, 8, 16))
    groups = slices * (4 // (group // 16))
    words = ((0 if group == 16 else 2) + groups + 3) // 4
    return (words * 4 + 7) // 8 * 8


def sg_slot_bytes(chunks, group):
    """prq_staging.prq3_small_group_slot_bytes."""
    return seed_area(chunks) + 128 * scale_row_bytes(group, chunks)


def sg_pipeline(units, gated, stage_bytes, stages, slots, group):
    """prq_staging.prq3_small_group_pipeline."""
    chunks = 2 if gated else 4
    halves = 2 if gated else 1
    slot = sg_slot_bytes(chunks, group)
    best = None
    for n in (slots + 1, slots):
        ring = max_ring(units, n, chunks)
        n_stages = min(stages, ring)
        while (
            n_stages > 2 and n_stages * stage_bytes + halves * n * slot > SHARED_LIMIT
        ):
            n_stages -= 1
        if n_stages < 2 or n_stages * stage_bytes + halves * n * slot > SHARED_LIMIT:
            continue
        if best is None or n_stages > best[2]:
            best = (chunks, n, n_stages, ring)
    if best is None:
        raise ValueError("no P3 small-group layout")
    return best


def test_scale_rows_hold_every_touched_slice():
    # 64-byte windows touch up to 4 slices (16 G16 bytes; 8 G32 bytes + offset 2),
    # 32-byte windows up to 2: the G128 slot size (8 bytes) is kept there.
    assert scale_row_bytes(16, 4) == 16 and scale_row_bytes(32, 4) == 16
    assert scale_row_bytes(16, 2) == 8 and scale_row_bytes(32, 2) == 8
    for chunks in (2, 4):
        window = 16 * chunks
        for x in range(0, 24, 8):  # window starts on the slice grid, 8-byte steps
            touched = (x + window - 1) // SLICE + 1
            assert touched <= max((y + window - 1) // SLICE + 1 for y in (0, 8, 16))


def stage_window_sg(
    plane, scales, slot, row_base, units, g16, row_limit, block, chunks
):
    """Model of stage_prq3_seed_window_small_groups: (dst, bytes) copies."""
    window = 16 * chunks
    row_bytes = units * SLICE
    per = 4 // g16
    groups = units * per
    scale_row = scale_row_bytes(16 * g16, chunks)
    copies = []
    for tid in range(128):
        for i in range(chunks):
            idx = tid + i * 128
            row, chunk = idx // chunks, idx % chunks
            byte = block * window + chunk * 16 - row_shift(row, units, chunks)
            if not (byte > -16 and byte < row_bytes and row < row_limit):
                continue
            src = (row_base + row) * row_bytes + byte
            assert src % 16 == 0 and 0 <= src and src + 16 <= len(plane)
            copies.append(
                (slot + slot_offset(row, chunk, chunks), plane[src : src + 16])
            )
        start = block * window - row_shift(tid, units, chunks)
        first_byte, last_byte = max(start, 0), min(start + window, row_bytes) - 1
        if not (last_byte >= first_byte and tid < row_limit):
            continue
        first = (first_byte // SLICE) * per
        last = (last_byte // SLICE) * per + per - 1
        byte = (row_base + tid) * groups + first
        words = (((byte & 3) + last - first) >> 2) + 1
        assert words * 4 <= scale_row, "slot scale row too small"
        base = slot + seed_area(chunks) + tid * scale_row
        for w in range(words):
            src = 4 * ((byte >> 2) + w)
            assert 0 <= src and src + 4 <= len(scales), "scale copy leaves the plane"
            copies.append((base + 4 * w, scales[src : src + 4]))
    return copies


def b_fragments_sg(buf, tags, slots, slot_bytes, units, g16, row_limit, k64, chunks):
    """Model of prq3_b_fragments_small_groups: {(row, word): (container, sign
    byte, SFB word)} for all lanes."""
    window_bytes = 16 * chunks
    per = 4 // g16
    groups = units * per
    scale_row = scale_row_bytes(16 * g16, chunks)

    def read(addr, want):
        tag = tags[addr]
        assert tag is not None, f"byte {addr} never copied"
        assert tag[0] == want, f"slot holds window {tag[0]}, read wants {want}"
        assert tag[1] <= k64, f"window {tag[0]} lands at slice {tag[1]}, read at {k64}"
        return buf[addr]

    def seed_u32(row, byte):
        window = byte // window_bytes
        addr = (
            (window % slots) * slot_bytes
            + slot_offset(row, (byte >> 4) & (chunks - 1), chunks)
            + (byte & 15)
        )
        return sum(read(addr + j, window) << (8 * j) for j in range(4))

    out = {}
    for warp, g, lane in itertools.product(range(4), range(4), range(32)):
        q, c = lane >> 2, lane & 3
        b_row = 8 * (warp * 4 + g) + q
        if b_row >= row_limit:
            continue  # zero scales
        rshift = row_shift(b_row, units, chunks)
        start = rshift + k64 * SLICE
        window = start // window_bytes
        first_slice = max(window * window_bytes - rshift, 0) // SLICE
        offset = (b_row * groups + first_slice * per) & 3
        base = (window % slots) * slot_bytes + seed_area(chunks) + b_row * scale_row
        first = offset + (k64 - first_slice) * per  # prq2_small_group_scales
        blocks = [read(base + first + b // g16, window) for b in range(4)]
        sfb = sum((blocks[b] & 0x7F) << (8 * b) for b in range(4))
        lo_byte = ((c * 3) >> 2) << 2
        hi_byte = (1 + (c >> 1)) << 2
        shift = (c * 24) & 31
        for h, word, blk in ((0, c, c >> 1), (1, c + 4, 2 + (c >> 1))):
            b0 = start + 12 * h
            lo = seed_u32(b_row, b0 + lo_byte)
            hi = seed_u32(b_row, b0 + hi_byte)
            container = ((lo | (hi << 32)) >> shift) & M32
            out[(b_row, word)] = (container & 0xFFFFFF, blocks[blk], sfb)
    return out


def run_sg_model(units, g16, slots, ring, row_base, row_limit, chunks, seed=0):
    """Simulate one 128-row task of the P3 G32/G16 K loop; check every decoded
    weight against the P3 codec with the right scale group."""
    per = 4 // g16
    groups = units * per
    rows = row_base + 256
    gen = torch.Generator().manual_seed(seed)
    plane_t = pack_p3_seeds(torch.randint(0, 4096, (rows, units * 16), generator=gen))
    plane = plane_t.contiguous().view(torch.uint8).flatten().tolist()
    scale_t = torch.randint(0, 256, (rows, groups), generator=gen)
    scales = scale_t.flatten().tolist()
    words = expand_words(P3, plane_t)
    slot_bytes = sg_slot_bytes(chunks, 16 * g16)
    buf = [0] * (slots * slot_bytes)
    tags = [None] * (slots * slot_bytes)
    num_windows = window_count(units, chunks)

    def issue(block, landed):
        slot = (block % slots) * slot_bytes
        for j in range(slot_bytes):
            tags[slot + j] = None
        for dst, data in stage_window_sg(
            plane, scales, slot, row_base, units, g16, row_limit, block, chunks
        ):
            assert slot <= dst and dst + len(data) <= slot + slot_bytes
            for j, v in enumerate(data):
                buf[dst + j] = v
                tags[dst + j] = (block, landed)

    for b in range(slots - 1):
        if b < num_windows:
            issue(b, 0)
    checked = 0
    for k64 in range(units):
        if issues(k64, chunks):
            nxt = freed(k64, chunks) + slots - 1
            if nxt < num_windows:
                issue(nxt, k64 + ring - 1)
        for (r, w), (container, sign_byte, sfb) in b_fragments_sg(
            buf, tags, slots, slot_bytes, units, g16, row_limit, k64, chunks
        ).items():
            even = ((container & 4095) * 1664525 + 1013904223) & 0xFFFF
            odd = (((container >> 12) & 4095) * 1664525 + 1013904223) & 0xFFFF
            assert even | (odd << 16) == int(words[row_base + r, 8 * k64 + w]), (
                r,
                k64,
                w,
            )
            # Word w covers K16 block w // 2 of the slice: sign of its own group.
            want = int(scale_t[row_base + r, (4 * k64 + w // 2) // g16])
            assert sign_byte == want, (r, k64, w)
            for b in range(4):
                got = (sfb >> (8 * b)) & 0xFF
                assert got == int(scale_t[row_base + r, (4 * k64 + b) // g16]) & 0x7F
            checked += 1
    assert checked == min(row_limit, 128) * units * 8
    return checked


# K/64 per row: Nemotron-H H 1024 / I 1536, E512/I2688 H 4096 / I 2688, E512/I640 H 2560 / I 640,
# Gemma 4 H 2816 / I 768 / I 704 (odd), plus small edge counts.
# Regular runs: odd and even counts, the I tail and the Nemotron-H rows (H 1024, I 1536 / 2304).
# pytest --full runs every count (E512/I2688, Gemma 4, E512/I640, one- and two-unit edges).
UNITS = (3, 11, 16, 24, 36)
UNITS_FULL = (1, 2, 3, 10, 11, 12, 16, 21, 24, 36, 40, 42, 44, 64)
# (row_base, row_limit): first task, a later task, the Gemma I-tail gate rows.
ROWS = ((0, 128), (128, 128), (704, 64))


def _sg_cases(units_list=UNITS):
    cases = []
    for units, g16, chunks, slots in itertools.product(
        units_list, (1, 2), (2, 4), (3, 4)
    ):
        top = max_ring(units, slots, chunks)
        for ring in sorted({2, top}):
            if ring < 2:
                continue
            for row_base, row_limit in ROWS:
                if (row_base * units * (4 // g16)) % 4:
                    continue  # host check: aligned scale words
                cases.append((units, g16, slots, ring, row_base, row_limit, chunks))
    return cases


def pytest_generate_tests(metafunc):
    """The staging model takes the regular row lengths, or every one with pytest --full
    (tests/infra/test_helpers/parametrize.py option; absent under a narrower conftest root)."""
    if (
        metafunc.function.__name__
        == "test_p3_small_group_staging_ring_and_decode_model"
    ):
        full = metafunc.config.getoption("--full", default=False)
        metafunc.parametrize(
            "units,g16,slots,ring,row_base,row_limit,chunks",
            _sg_cases(UNITS_FULL if full else UNITS),
        )


def test_p3_small_group_staging_ring_and_decode_model(
    units, g16, slots, ring, row_base, row_limit, chunks
):
    run_sg_model(units, g16, slots, ring, row_base, row_limit, chunks)


def test_p3_small_group_model_rejects_a_ring_too_deep():
    """The scales ride the seed windows: the P3 ring bound stays tight."""
    for units, chunks, slots in ((64, 4, 4), (42, 4, 3), (44, 2, 3)):
        top = max_ring(units, slots, chunks)
        with pytest.raises(AssertionError, match="lands at slice"):
            run_sg_model(units, 1, slots, top + 1, 0, 128, chunks)


def _p2_pipeline(gated, tile_m):
    """prq_staging._prq2_pipeline."""
    return (4, 2, 4) if gated else (4, 3, 3 if tile_m == 128 else 4)


# (gated, tile_m, units): phase 1 of Gemma 4 (gated, K 2816) and E512/I640 (gated,
# K 2560); ReLU2 phase 1 / phase 2 at Nemotron-H, E512/I640 I 640 and Gemma I 704/768.
LAYOUTS = [(True, 64, u) for u in (16, 40, 44)]
LAYOUTS += [
    (False, m, u) for m in (64, 128) for u in (10, 11, 12, 16, 21, 24, 36, 42, 64)
]


@pytest.mark.parametrize("group", [16, 32])
@pytest.mark.parametrize("gated,tile_m,units", LAYOUTS)
def test_p3_small_group_layout_fits_two_ctas(gated, tile_m, units, group):
    _, slots, stages = _p2_pipeline(gated, tile_m)
    halves = 2 if gated else 1
    stage_bytes = tile_m * 36
    chunks, n, n_stages, ring = sg_pipeline(
        units, gated, stage_bytes, stages, slots, group
    )
    assert 2 <= n_stages <= min(stages, ring)
    assert (
        n_stages * stage_bytes + halves * n * sg_slot_bytes(chunks, group)
        <= SHARED_LIMIT
    )
    assert min(8, ring, n_stages * stage_bytes // (32 * 36)) >= 2


def test_p3_small_group_constants_match_the_kernel():
    """On a CuTe host: kernel helpers and set_prq3_small_groups layouts match the models."""
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels import nvfp4_phase1 as p1
    from b12x.moe._shared.kernels import prq_staging as ps
    from b12x.moe._shared.kernels import nvfp4_phase2 as p2

    for group, chunks in itertools.product((16, 32), (2, 4)):
        assert ps.prq3_small_group_row_bytes(group, chunks) == scale_row_bytes(
            group, chunks
        )
        assert ps.prq3_small_group_slot_bytes(chunks, group) == sg_slot_bytes(
            chunks, group
        )
    for group, activation, units in itertools.product(
        (16, 32), ("relu2", "silu", "gelu_tanh"), (16, 40, 44, 64)
    ):
        k = p1.Nvfp4MaterializedPhase1Kernel(activation=activation, prq2=True)
        _, base_slots, base_stages = ps._prq2_pipeline(k.is_gated, k.tile_m, phase=1)
        k.set_prq3(units)
        k.set_prq3_small_groups(group, units)
        expect = sg_pipeline(
            units, k.is_gated, k.stage_bytes, base_stages, base_slots, group
        )
        assert (k.prq3_chunks, k.prq2_slots, k.stages, k.prq2_max_ring) == expect
        assert k.prq2_slot_bytes == sg_slot_bytes(k.prq3_chunks, group)
        assert k.shared_bytes <= max(SHARED_LIMIT, k.epilogue_bytes)
    for group, units in itertools.product((16, 32), (10, 11, 12, 21, 24, 42)):
        k = p2.Nvfp4MaterializedPhase2Kernel(prq2=True)
        _, base_slots, base_stages = ps._prq2_pipeline(False, k.tile_m, phase=2)
        k.set_prq3(units)
        k.set_prq3_small_groups(group)
        expect = sg_pipeline(
            units, False, k.stage_bytes, base_stages, base_slots, group
        )
        assert (k.prq3_chunks, k.prq2_slots, k.stages, k.prq2_max_ring) == expect
        assert k.shared_bytes <= SHARED_LIMIT
    with pytest.raises(ValueError, match="FC2 G64"):
        k = p2.Nvfp4MaterializedPhase2Kernel(prq2=True)
        k.set_prq3(11)
        k.set_prq2_fc2_g64(11)
        k.set_prq3_small_groups(32)


# --- fused A4 loop and A16: per-word groups of one aligned scale word ----------------


@pytest.mark.parametrize(
    "group,k", [(16, 704), (16, 4096), (32, 704), (32, 2688), (32, 640)]
)
def test_fused_loop_p3_words_take_their_own_group(group, k):
    """The A4 loop decodes P3 containers c and c + 4 of a K64 slice (K32 groups 2s
    and 2s + 1); their K16 blocks are c // 2 and 2 + c // 2, read from the slice's
    aligned scale word with sc0 / sc0_hi."""
    g16 = group // 16
    groups = k // group
    for row in range(0, 64, 5):
        for k64 in range(k // 64):
            byte = row * groups + k64 * (64 // group)
            offset = byte & 3
            for c in range(4):
                for container, blk in ((c, c >> 1), (c + 4, 2 + (c >> 1))):
                    assert offset + blk // g16 < 4
                    k_index = 64 * k64 + 8 * container
                    assert (
                        byte >> 2
                    ) * 4 + offset + blk // g16 == row * groups + k_index // group


# ---------------------------------------------------------------- GPU (SM12x) checks


def _require_gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("cutlass")
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("P3 G32/G16 runs on SM120/SM121")
    return device


def _random_p3(e, n13, h, i, gen, device, group, replicate_from=None):
    """Random P3 seeds and signed scales; replicate_from=128 repeats each G128
    scale over its 128 / group small groups (same values as the G128 planes)."""
    from b12x.moe import fused_moe as moe

    def seeds(rows, k):
        return pack_p3_seeds(
            torch.randint(0, 4096, (e, rows, k // 4), generator=gen)
        ).to(device)

    def scales(rows, k):
        g = replicate_from or group
        s = (torch.randn(e, rows, k // g, generator=gen) * 0.02).to(torch.float8_e4m3fn)
        if replicate_from:
            s = (
                s.view(torch.uint8)
                .repeat_interleave(replicate_from // group, -1)
                .view(torch.float8_e4m3fn)
            )
        return s.to(device)

    return moe.PRQ2Weights(
        w13_seeds=seeds(n13, h).view(torch.uint8),
        w13_scales=scales(n13, h),
        w2_seeds=seeds(h, i).view(torch.uint8),
        w2_scales=scales(h, i),
    )


def _with_scales(weights, w13_scales, w2_scales):
    from b12x.moe import fused_moe as moe

    return moe.PRQ2Weights(
        w13_seeds=weights.w13_seeds,
        w13_scales=w13_scales,
        w2_seeds=weights.w2_seeds,
        w2_scales=w2_scales,
    )


def _plan(geometry, activation, group, cutoff=0):
    from b12x.moe import fused_moe as moe

    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(
            format="prq2", prq2_group_size=group, w13_layout="w13", prq_codec="p3"
        ),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity=activation,
            io_dtype=torch.bfloat16,
            a16_max_tokens=cutoff,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


def _p3_control(weights, geometry, activation, device):
    """ModelOpt NVFP4 experts with the expanded P3 payload and per-K16 scales."""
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


def _no_weight_copy(experts, weights):
    """The prepared handle reads the caller's seed and scale planes in place."""
    prepared = experts._impl if hasattr(experts, "_impl") else experts
    ptrs = set()

    def walk(obj, depth=0):
        if isinstance(obj, torch.Tensor):
            ptrs.add(obj.untyped_storage().data_ptr())
        elif depth < 3 and dataclasses.is_dataclass(obj):
            for f in dataclasses.fields(obj):
                walk(getattr(obj, f.name), depth + 1)
        elif depth < 3 and isinstance(obj, (tuple, list)):
            for v in obj:
                walk(v, depth + 1)
        elif depth < 3 and hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                walk(v, depth + 1)

    walk(prepared)
    for t in (
        weights.w13_seeds,
        weights.w13_scales,
        weights.w2_seeds,
        weights.w2_scales,
    ):
        assert t.untyped_storage().data_ptr() in ptrs


# Nemotron-H routed ReLU2 shapes:
# 240 x 1536 and 432 x 2304 experts, H 1024, top-9.
GPU_CASES = [
    ((240, 1024, 1536), 9, "relu2"),
    ((432, 1024, 2304), 9, "relu2"),
]
# 1 and 8: fused A4 loop (M8 route blocks); 128: fused loop (M16); 512: the default
# path (staged phases at 240 experts, fused M16 loop at 432).
GPU_TOKENS = [1, 8, 128, 512]


def _staged_override(tokens, activation):
    from .test_prq2_small_groups import _staged_config

    return _staged_config() if tokens > 128 and activation == "relu2" else None


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", GPU_TOKENS)
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES)
def test_p3_small_group_a4_matches_the_fp32_a4_reference(
    geometry, topk, activation, tokens, group
):
    """A4 against the FP32 reference with the same NVFP4 input and intermediate
    quantization (_check_close, the bound of the other P3 reference tests).  The
    expanded NVFP4 control runs as a report line only: at Nemotron-H 432 x 2304, N 128,
    G16 its own path is 2.4x further from this reference (relative L2 0.0055) than
    P3 (0.0023), which made the control bound fail by 0.0006 (gate-p3g-2).  The
    report runs only with PRQ_SMALL_GROUP_NVFP4_REPORT=1 (it expands all experts)."""
    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .prq2_validation import check_a4_equivalence
    from .test_prq2_small_groups import _check_close, _run
    from .test_prq3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(3303 + group)
    weights = _random_p3(
        e, (1 if activation == "relu2" else 2) * i, h, i, gen, device, group
    )
    experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == f"prq3_r{group}"
    _no_weight_copy(experts, weights)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    plan, actual = _run(experts, x, ids, route_weights)
    query = plan.variants[tokens].query if hasattr(plan, "variants") else plan.query
    assert query.quant_mode == "nvfp4"
    expected = _fp32_reference(weights, x, ids, route_weights, activation, a4=True)
    _check_close(actual, expected, f"A4 N={tokens}")
    if os.environ.get("PRQ_SMALL_GROUP_NVFP4_REPORT") != "1":
        return  # the report-only control expands every expert (> 8 GB at 432 x 2304)
    control = _p3_control(weights, geometry, activation, device)
    _, nvfp4 = _run(
        control, x, ids, route_weights, _staged_override(tokens, activation)
    )
    try:
        report = check_a4_equivalence(
            actual, nvfp4, absolute_bound=_bf16_output_bound(nvfp4.float())
        )
    except AssertionError as error:
        report = str(error)
    print(
        f"NVFP4 control report (not gated) N={tokens} G{group}: {report}; "
        f"control vs FP32 A4 reference relative L2 "
        f"{float((nvfp4.float() - expected).norm() / expected.norm()):.5f}"
    )


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
@pytest.mark.parametrize("geometry,topk,activation", GPU_CASES)
def test_p3_replicated_small_groups_equal_the_g128_kernel(
    geometry, topk, activation, tokens, group
):
    """G32/G16 planes that repeat the G128 bytes give the MMA the same operands as
    the P3 G128 kernel: outputs bit-identical where the G128 path is deterministic
    (two G128 runs equal), else within the A4 equivalence bound."""
    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .prq2_validation import check_a4_equivalence
    from .test_prq2_small_groups import _g128_scales, _run
    from .test_prq3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(1283 + group)
    small = _random_p3(
        e,
        (1 if activation == "relu2" else 2) * i,
        h,
        i,
        gen,
        device,
        group,
        replicate_from=128,
    )
    g128 = _with_scales(
        small,
        _g128_scales(small.w13_scales, group),
        _g128_scales(small.w2_scales, group),
    )
    small_experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group), weights=small
    )
    g128_experts = moe.prepare_weights(
        plan=_plan(geometry, activation, 128), weights=g128
    )
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    # Both sides take the same backend (staged phases above N 128): at Nemotron-H 432 x 2304,
    # N 512 the default would pick the fused M16 loop for the small groups only.
    override = _staged_override(tokens, activation)
    _, actual = _run(small_experts, x, ids, route_weights, override)
    _, expected = _run(g128_experts, x, ids, route_weights, override)
    _, again = _run(g128_experts, x, ids, route_weights, override)
    # _run sets deterministic_output: the G128 path must repeat bit for bit, and the
    # small groups (same MMA operands, same backend) must equal it.
    assert torch.equal(expected, again), "G128 A4 path is not deterministic"
    assert torch.equal(actual, expected)


def _fp32_reference(weights, x, ids, route_weights, activation, a4):
    """FP32 MoE reference on the decoded P3 weights (any scale group). a4: NVFP4
    input and intermediate as the A4 kernels; else BF16 activations (A16)."""
    from tests.experimental.b12x.moe.test_prq2_a4_fused import _nvfp4

    def decode(seeds, scales):
        words = expand_words(P3, seeds)
        codes = (
            (words[..., None] >> (4 * torch.arange(8, device=seeds.device))) & 15
        ).flatten(-2)
        values = torch.tensor(E2M1_VALUES, device=seeds.device)[codes]
        group = codes.shape[-1] // scales.shape[-1]
        return values * scales.float().repeat_interleave(group, dim=-1)

    quant = _nvfp4 if a4 else (lambda v: v)
    i = weights.w2_seeds.shape[2] * 8 // 3  # P3 seed bytes 3K/8
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        expected = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        xq = quant(x.float())
        for expert in ids.unique().tolist():
            rows, slots = (ids == expert).nonzero(as_tuple=True)
            w13 = decode(weights.w13_seeds[expert], weights.w13_scales[expert]).double()
            w2 = decode(weights.w2_seeds[expert], weights.w2_scales[expert]).double()
            hid = (xq[rows].double() @ w13.T).float()
            if activation == "relu2":
                act = torch.relu(hid) ** 2
            else:
                gate = hid[:, i:]
                g = (
                    torch.nn.functional.silu(gate)
                    if activation == "silu"
                    else torch.nn.functional.gelu(gate, approximate="tanh")
                )
                act = g * hid[:, :i]
            y = (quant(act.bfloat16().float()).double() @ w2.T).float()
            expected.index_add_(0, rows, y * route_weights[rows, slots, None].float())
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    return expected


# A16 decode on the same A4 planes (a16_max_tokens): the Nemotron-H cases.
A16_CASES = GPU_CASES


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [1, 8, 64, 128])
@pytest.mark.parametrize("geometry,topk,activation", A16_CASES)
def test_p3_small_group_a16_decode_on_the_a4_planes(
    geometry, topk, activation, tokens, group
):
    """Decode at or below a16_max_tokens (128) runs W4A16 (BF16 activations) on the
    prq3_r32/r16 planes. FP32 reference; CUDA graph replay equals eager."""
    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_prq2_small_groups import _check_close, _run
    from .test_prq3_staged import _routes

    e, h, i = geometry
    gen = torch.Generator().manual_seed(1600 + group)
    weights = _random_p3(
        e, (1 if activation == "relu2" else 2) * i, h, i, gen, device, group
    )
    experts = moe.prepare_weights(
        plan=_plan(geometry, activation, group, cutoff=128), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == f"prq3_r{group}"
    _no_weight_copy(experts, weights)
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    exec_plan, actual, replayed = _run(experts, x, ids, route_weights, graph=True)
    query = (
        exec_plan.variants[tokens].query
        if hasattr(exec_plan, "variants")
        else exec_plan.query
    )
    assert query.quant_mode == "w4a16"
    assert torch.equal(actual, replayed)
    expected = _fp32_reference(weights, x, ids, route_weights, activation, a4=False)
    _check_close(actual, expected, f"A16 N={tokens}")


@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("tokens", [8, 512])
@pytest.mark.parametrize("case", [0, 1])
def test_p3_small_group_a4_graph_replay_equals_eager(case, tokens, group):
    """A4 (fused loop at N 8, staged phases at N 512) in a CUDA graph: replay
    equals eager bit for bit (both Nemotron-H cases)."""
    device = _require_gpu()
    from b12x.moe import fused_moe as moe

    from .test_prq2_small_groups import _run
    from .test_prq3_staged import _routes

    (e, h, i), topk, activation = GPU_CASES[case]
    gen = torch.Generator().manual_seed(2200 + group)
    weights = _random_p3(
        e, (1 if activation == "relu2" else 2) * i, h, i, gen, device, group
    )
    experts = moe.prepare_weights(
        plan=_plan((e, h, i), activation, group), weights=weights
    )
    x, ids, route_weights = _routes(tokens, h, e, topk, gen, device)
    # N 512 forces the staged phases (the default at 432 experts is the fused M16 loop).
    plan, actual, replayed = _run(
        experts, x, ids, route_weights, _staged_override(tokens, activation), graph=True
    )
    query = plan.variants[tokens].query if hasattr(plan, "variants") else plan.query
    assert query.quant_mode == "nvfp4"
    assert torch.equal(actual, replayed)
