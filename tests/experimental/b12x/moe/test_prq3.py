"""PRQ3 (P3, 12-bit seeds, b12x._lib.prq_codec.P3) fused MoE on the A4 planes.

P3 stores one 12-bit seed per 4 weights, packed 8 seeds in 3 int32 per 32
weights (seeds int32[E,N,3K/32], 48 bytes per row and K128), and the PRQ2 signed
E4M3 G128 scales (FC2 G64 at Gemma 4 I 704: 264-byte rows, 8-byte aligned).
Plans are A4 with an A16 cutoff, as P1: A16 (W2A16 kernel on the row planes)
serves N <= cutoff, the fused A4 loop N <= 128, the staged phases larger N.
Gates: A16 against the FP32 decoded reference, A4 against an expanded NVFP4
control (prq2_validation.expand_prq2_projection(codec="p3")).

K3 (W4A16 kernel): A16 N <= 8 and the fused A4 loop N <= 128, plus CPU models
of the P3 ring staging and decode addresses (_stage_prq3_seeds, _prq3_word_addr,
_prq3_container in moe/_shared/kernels/w4a16/kernel.py). K4 adds the staged
phases (N > 128).
"""

import ast
from pathlib import Path

import pytest
import torch

from b12x._lib.prq_codec import P3, pack_p3_seeds
from b12x.moe import fused_moe as moe
from tests.experimental.b12x.moe.prq2_validation import drop_cached_expert_views  # noqa: F401


def _plan(
    cutoff, geometry, nonlinearity="relu2", *, mode="a4", group=128, w2_group=None
):
    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(
            format="prq2",
            prq2_group_size=group,
            w13_layout="w13",
            prq_codec="p3",
            prq2_w2_group_size=w2_group,
        ),
        activation=moe.ActivationSpec(
            mode=mode,
            nonlinearity=nonlinearity,
            io_dtype=torch.bfloat16,
            a16_max_tokens=cutoff,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


def test_p3_plans_select_prq3_r128():
    plan = _plan(8, (2, 128, 256))._impl
    assert plan.w4a16_scale_format == "prq3_r128"
    assert plan.prq_codec == "p3"
    g64 = _plan(8, (2, 256, 704), "gelu_tanh", w2_group=64)._impl
    assert g64.w4a16_scale_format == "prq3_r128_w2g64"


@pytest.mark.parametrize(
    "kwargs,match",
    [(dict(mode="a16"), "A4 mode"), (dict(group=256), "divisible by 256")],
)
def test_p3_rejects_unsupported_plans(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _plan(0, (2, 128, 256), **kwargs)


def _random_p3(e, n13, h, i, gen, device, w2_group=128):
    def seeds(rows, k):
        s = torch.randint(0, 4096, (e, rows, k // 4), generator=gen)
        return pack_p3_seeds(s).to(device)  # int32 [E, rows, 3K/32]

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


def test_p3_random_weights_have_kernel_geometry():
    w = _random_p3(
        2, 1536, 1024, 704, torch.Generator().manual_seed(0), "cpu", w2_group=64
    )
    assert w.w13_seeds.shape == (2, 1536, 384) and w.w13_seeds.dtype == torch.uint8
    assert w.w2_seeds.shape == (2, 1024, 264)  # 264 bytes per FC2 row (Gemma 4 I 704)
    assert P3.seed_bytes(1024) == 384 and P3.seed_bytes(704) == 264


def _decoded_p3(seeds, scales):
    from b12x._lib.prq_codec import E2M1_VALUES, expand_words

    words = expand_words(P3, seeds)
    shifts = 4 * torch.arange(8, device=seeds.device)
    codes = ((words[..., None] >> shifts) & 15).flatten(-2)
    values = torch.tensor(E2M1_VALUES, device=seeds.device)
    group = codes.shape[-1] // scales.shape[-1]
    return values[codes] * scales.float().repeat_interleave(group, dim=-1)


def _reference_p3(weights, x, ids, route_weights, i, activation, *, a4=False):
    """FP32 reference: A16 (BF16 activations) or A4 (NVFP4 activations, the
    test_prq1._a4_reference_p1 recipe) with the P3 decode."""
    from tests.experimental.b12x.moe.test_prq2_a4_fused import _nvfp4

    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xq = _nvfp4(x.float()) if a4 else x.float()
    for expert in ids.unique().tolist():
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        w13 = _decoded_p3(
            weights.w13_seeds[expert], weights.w13_scales[expert]
        ).double()
        w2 = _decoded_p3(weights.w2_seeds[expert], weights.w2_scales[expert]).double()
        h = (xq[tokens].double() @ w13.T).float()
        if not a4:
            h = h.bfloat16().float()
        if activation == "relu2":
            act = h.relu().square()
        else:
            up, gate = h[:, :i], h[:, i:]
            g = (
                torch.nn.functional.silu(gate)
                if activation == "silu"
                else torch.nn.functional.gelu(gate, approximate="tanh")
            )
            act = g.bfloat16().float() * up if not a4 else g * up
        act = _nvfp4(act.bfloat16().float()) if a4 else act.bfloat16().float()
        y = (act.double() @ w2.T).float()
        out.index_add_(0, tokens, y * route_weights[tokens, slots, None].float())
    return out


def _nvfp4_control(weights, geometry, activation, device):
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


def _require_gb10():
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device) not in ((12, 1), (12, 0)):
        pytest.skip("PRQ3 runs on SM121 (GB10) and SM120")
    return device


def _routes(tokens, e, topk, h, gen, device, gain):
    x = (torch.randn(tokens, h, generator=gen) * gain).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
        device
    )
    return x, ids, route_weights


# (geometry, top-k, activation, token counts): the test_prq1.py shapes. A16 serves
# N <= 8, the fused A4 loop N <= 128 (the staged phases above, K4).
CASES = [
    ((240, 1024, 1536), 9, "relu2", (1, 2, 8, 64, 128)),  # Nemotron-H
    ((512, 1024, 2688), 22, "relu2", (1, 8, 128)),  # E512/I2688 routed, FC2 1008-B rows
    ((512, 2560, 640), 10, "silu", (1, 8, 128)),  # E512/I640 SwiGLU
    ((128, 2816, 768), 8, "gelu_tanh", (1, 8, 128)),  # Gemma 4 GeGLU, I 768
]


@pytest.mark.parametrize("geometry,topk,activation,token_counts", CASES)
def test_p3_a16_and_a4_match_their_references(geometry, topk, activation, token_counts):
    device = _require_gb10()
    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from .prq2_validation import check_a4_equivalence
    from .test_prq2_hybrid import _assert_bf16_bound, _run

    e, h, i = geometry
    gated = activation != "relu2"
    gen = torch.Generator().manual_seed(4243)
    weights = _random_p3(e, (2 if gated else 1) * i, h, i, gen, device)
    cutoff = 8
    hybrid = moe.prepare_weights(
        plan=_plan(cutoff, geometry, activation), weights=weights
    )
    assert hybrid._impl.w1_fp4.dtype == torch.int32
    assert hybrid._impl.w1_fp4.data_ptr() == weights.w13_seeds.data_ptr()
    control = _nvfp4_control(weights, geometry, activation, device)
    for tokens in token_counts:
        x, ids, route_weights = _routes(tokens, e, topk, h, gen, device, 0.125)
        plan, actual = _run(hybrid, x, ids, route_weights)
        query = plan.variants[tokens].query if hasattr(plan, "variants") else plan.query
        if tokens <= cutoff:
            assert query.quant_mode == "w4a16"
            previous = torch.backends.cuda.matmul.fp32_precision
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            try:
                expected = _reference_p3(weights, x, ids, route_weights, i, activation)
            finally:
                torch.backends.cuda.matmul.fp32_precision = previous
            _assert_bf16_bound(actual, expected)
        else:
            assert query.quant_mode == "nvfp4"
            _, expected = _run(control, x, ids, route_weights)
            check_a4_equivalence(
                actual, expected, absolute_bound=_bf16_output_bound(expected.float())
            )


@pytest.mark.parametrize("tokens", [1, 8, 64, 128])
def test_p3_gemma4_fc2_g64_at_i_704(tokens):
    """Gemma 4 at the true I 704: FC1 G128, FC2 G64 (264-byte P3 rows, 8-byte
    row starts, 8-byte copies). A16 (N <= 8) meets the BF16 bound; the fused A4
    loop meets the NVFP4-oracle bound."""
    device = _require_gb10()
    from .test_prq2_hybrid import _assert_bf16_bound, _run

    e, h, i, topk, activation = 128, 2816, 704, 8, "gelu_tanh"
    gen = torch.Generator().manual_seed(7043)
    weights = _random_p3(e, 2 * i, h, i, gen, device, w2_group=64)
    experts = moe.prepare_weights(
        plan=_plan(8, (e, h, i), activation, w2_group=64), weights=weights
    )
    assert experts.plan._impl.w4a16_scale_format == "prq3_r128_w2g64"
    x, ids, route_weights = _routes(tokens, e, topk, h, gen, device, 0.5)
    _, actual = _run(experts, x, ids, route_weights)
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        expected = _reference_p3(
            weights, x, ids, route_weights, i, activation, a4=tokens > 8
        )
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    if tokens <= 8:
        _assert_bf16_bound(actual, expected)
        return
    delta = (actual.float() - expected).norm() / expected.norm()
    assert torch.isfinite(actual).all()
    assert delta < 0.01, f"A4 relative L2={delta.item()} at N={tokens}"
    torch.testing.assert_close(
        actual.float(), expected, rtol=0.03, atol=float(expected.abs().max()) * 0.02
    )


# Decode runs in A16 at every decode size, prefill A4. The A16
# cutoff covers the decode batch sizes in use (128 rows); every A16 step meets the
# FP32-reference BF16 bound on the same A4 planes (no weight copy).
A16_DECODE_CASES = [
    ((512, 1024, 2688), 22, "relu2", 128),  # E512/I2688 routed (FC2 1008-B rows)
    ((240, 1024, 1536), 9, "relu2", 128),  # Nemotron-H
    ((512, 2560, 640), 10, "silu", 128),  # E512/I640 SwiGLU
    ((128, 2816, 704), 8, "gelu_tanh", 64),  # Gemma 4 I 704, FC2 G64 (264-B rows)
]


@pytest.mark.parametrize("geometry,topk,activation,w2_group", A16_DECODE_CASES)
@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
def test_p3_a16_decode_up_to_128_rows_matches_the_reference(
    geometry, topk, activation, w2_group, tokens
):
    device = _require_gb10()
    from .test_prq2_hybrid import _assert_bf16_bound, _run

    e, h, i = geometry
    gated = activation != "relu2"
    gen = torch.Generator().manual_seed(4245 + tokens)
    weights = _random_p3(
        e, (2 if gated else 1) * i, h, i, gen, device, w2_group=w2_group
    )
    experts = moe.prepare_weights(
        plan=_plan(
            128, geometry, activation, w2_group=None if w2_group == 128 else w2_group
        ),
        weights=weights,
    )
    assert experts._impl.w1_fp4.data_ptr() == weights.w13_seeds.data_ptr()  # no copy
    x, ids, route_weights = _routes(tokens, e, topk, h, gen, device, 0.125)
    plan, actual = _run(experts, x, ids, route_weights)
    query = plan.variants[tokens].query if hasattr(plan, "variants") else plan.query
    assert query.quant_mode == "w4a16"
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        expected = _reference_p3(weights, x, ids, route_weights, i, activation)
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    _assert_bf16_bound(actual, expected)


# ---------------------------------------------------------------------------
# CPU models of the W4A16 kernel P3 addressing (no CuTe, no GPU).

_KERNEL = (
    Path(__file__).resolve().parents[4]
    / "flashinfer/experimental/b12x/moe/_shared/kernels/w4a16/kernel.py"
)
_SLOT_BYTES = 128  # kernel._PRQ2_ROWS_SLOT_BYTES
_M32 = 0xFFFFFFFF


def _kernel_ring_max_lag():
    """kernel._prq3_ring_max_lag, taken from the source (kernel.py needs CUDA)."""
    tree = ast.parse(_KERNEL.read_text())
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "_prq3_ring_max_lag")
        or (
            isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "")
            in ("_PRQ2_ROWS_SLOT_BYTES", "_PRQ3_WINDOW_BYTES", "_PRQ3_WINDOW_SLOTS")
        )
    ]
    assert len(nodes) == 4
    namespace = {}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(_KERNEL), "exec"),
        namespace,
    )
    assert namespace["_PRQ2_ROWS_SLOT_BYTES"] == _SLOT_BYTES
    return namespace["_prq3_ring_max_lag"]


def _byte_addr(n_local, rel, tile_n):
    """kernel._prq3_byte_addr(slots=0): slot (rel >> 6) % 4, 64-byte rows, chunk ^ ((n >> 1) & 3)."""
    pos = rel & 63
    return (
        ((rel >> 6) & 3) * tile_n * 64
        + n_local * 64
        + (((pos >> 4) ^ ((n_local >> 1) & 3)) << 4)
        + (pos & 15)
    )


def _word_addr(n_local, shift, word, tile_n):
    """kernel._prq3_word_addr(slots=0, n_local, shift, word)."""
    return _byte_addr(n_local, shift * 8 + word * 4, tile_n)


def _row_shift(source_n, k):
    """kernel._prq2_row_shift (P3): 8-byte units of the row start after a 64-byte window."""
    return (source_n * (P3.seed_bytes(k) // 8)) & 7


def _prmt(a, b, selector):
    """PTX prmt.b32 (default mode): nibble i picks byte i; bit 3 replicates its sign."""
    src = (a | (b << 32)).to_bytes(8, "little")
    out = 0
    for i in range(4):
        nib = (selector >> (4 * i)) & 15
        byte = src[nib & 7]
        if nib & 8:
            byte = 0xFF if byte & 0x80 else 0
        out |= byte << (8 * i)
    return out


def _prq3_fp4_word(container):
    """intrinsics.prq3_fp4_word(container, 0)."""
    even = ((container & 4095) * 1664525 + 1013904223) & _M32
    odd = (((container >> 12) & 4095) * 1664525 + 1013904223) & _M32
    return _prmt(even, odd, 0x5410)


def _stage_copies(tile_idx, k, tile_k, tile_n, e, n_total, expert, rows, range_start=0):
    """kernel._stage_prq3_seeds (tune C4): (n_local, ring byte, global byte, size) per copy."""
    tile_bytes = P3.seed_bytes(tile_k)
    row_bytes = P3.seed_bytes(k)
    copy16 = k % 128 == 0 and tile_bytes % 16 == 0
    piece = 16 if copy16 else 8
    out = []
    for n_local in range(tile_n):
        shift = _row_shift(rows[n_local], k) * 8
        rel = shift + tile_bytes * tile_idx
        last_w = (rel + tile_bytes - 1) >> 6
        wins = []
        if tile_idx == range_start or ((rel - 1) >> 6) < last_w:
            wins.append(last_w)
        if tile_idx == range_start and (rel >> 6) < last_w:
            wins.append(rel >> 6)
        for w in wins:
            for j in range(64 // piece):
                row_byte = w * 64 + j * piece - shift
                if not 0 <= row_byte < row_bytes:
                    continue
                src = (expert * n_total + rows[n_local]) * row_bytes + row_byte
                out.append(
                    (
                        n_local,
                        _byte_addr(n_local, w * 64 + j * piece, tile_n),
                        src,
                        piece,
                    )
                )
    return out


# (K, tile_k): E512/I2688 FC1 / FC2 (1008-B rows, 21 K128), E512/I640, Gemma 4 FC1,
# I 768 and FC2 K 704 (264-B rows: 8-B units, half last K128 tile).
GEOMETRIES = [
    (1024, 128),
    (2688, 128),
    (640, 128),
    (2560, 128),
    (2816, 128),
    (768, 128),
    (704, 128),
    (704, 64),
    (1024, 64),
]


@pytest.mark.parametrize("k,tile_k", GEOMETRIES)
def test_p3_staging_copies_cover_each_row_once_and_aligned(k, tile_k):
    e, n_total, tile_n = 2, 24, 16
    rows = list(range(n_total - tile_n, n_total))  # a non-zero row base
    row_bytes = P3.seed_bytes(k)
    tiles = -(-k // tile_k)
    for expert in range(e):
        seen = {}
        for t in range(tiles):
            copies = _stage_copies(t, k, tile_k, tile_n, e, n_total, expert, rows)
            per_row = {}
            for n_local, dst, src, size in copies:
                assert size in (8, 16)
                if size == 16:
                    assert k % 128 == 0 and tile_k == 128
                assert src % size == 0 and dst % size == 0  # cp.async alignment
                row_base = (expert * n_total + rows[n_local]) * row_bytes
                rel = src - row_base
                assert 0 <= rel and rel + size <= row_bytes  # never past the row
                # Pieces come from whole 64-byte aligned memory windows.
                assert (src // 64) * 64 >= row_base - 56
                assert dst + size <= 2 * _SLOT_BYTES * tile_n
                for b in range(rel, rel + size):
                    assert (n_local, b) not in seen
                    seen[(n_local, b)] = t
                per_row[n_local] = per_row.get(n_local, 0) + size
            # A tile loads at most 64 bytes per row after the first (one new window).
            if t:
                assert all(v <= 64 for v in per_row.values())
        assert len(seen) == tile_n * row_bytes


def _p3_rows(k, rows, gen):
    seeds = torch.randint(0, 4096, (rows, k // 4), generator=gen)
    packed = pack_p3_seeds(seeds)
    from b12x._lib.prq_codec import expand_words

    return packed, expand_words(P3, packed)  # int32 [rows, 3K/32], words [rows, K/8]


def _decode_a16(ring, n_local, shift, tile_idx, kt, tile_k, tile_n):
    """kernel._load_decode_prq2_rows_fragment, P3 branch: words 2k, 2k + 1."""
    k16 = tile_idx * (tile_k // 16) + kt
    odd = k16 & 1
    word = 3 * (k16 >> 1) + odd
    sel = 0x3210 + odd * 0x2222
    lo = int.from_bytes(ring[_word_addr(n_local, shift, word, tile_n) :][:4], "little")
    hi = int.from_bytes(
        ring[_word_addr(n_local, shift, word + 1, tile_n) :][:4], "little"
    )
    return _prq3_fp4_word(_prmt(lo, hi, sel)), _prq3_fp4_word(
        _prmt(lo, hi, sel + 0x3333)
    )


def _decode_a4(ring, n_local, shift, tile_idx, k_warp, c, tile_k, tile_n):
    """kernel._prq2_a4_k64_slice, P3 branch: words c and c + 4 of K64 slice."""

    def container(group):  # kernel._prq3_container
        lo = 3 * group + ((3 * c) >> 2)
        hi = 3 * group + (c >> 1) + 1
        lo_w = int.from_bytes(
            ring[_word_addr(n_local, shift, lo, tile_n) :][:4], "little"
        )
        hi_w = int.from_bytes(
            ring[_word_addr(n_local, shift, hi, tile_n) :][:4], "little"
        )
        return _prmt(lo_w, hi_w, 0x3210 + ((3 * c) & 3) * 0x1111)

    group = 2 * ((tile_k // 64) * tile_idx + k_warp)
    return _prq3_fp4_word(container(group)), _prq3_fp4_word(container(group + 1))


def _run_ring(k, tile_k, in_flight, seed=0):
    """Stage tiles in_flight ahead of the decoded tile (stages - 1 = in_flight),
    as the kernel pipeline; return the number of wrong A16 / A4 words."""
    tile_n, n_total, e, expert = 16, 24, 2, 1
    gen = torch.Generator().manual_seed(seed)
    packed, words = _p3_rows(k, e * n_total, gen)
    rows = list(range(n_total - tile_n, n_total))
    memory = packed.contiguous().view(torch.uint8).flatten().tolist()
    ring = bytearray(b"\xa5" * (2 * _SLOT_BYTES * tile_n))
    tiles = -(-k // tile_k)

    def stage(t):
        for _, dst, src, size in _stage_copies(
            t, k, tile_k, tile_n, e, n_total, expert, rows
        ):
            ring[dst : dst + size] = bytes(memory[src : src + size])

    for t in range(min(in_flight, tiles)):
        stage(t)
    wrong = 0
    for t in range(tiles):
        if t + in_flight < tiles:
            stage(t + in_flight)  # issued before tile t is read
        for n_local in range(tile_n):
            want = words[expert * n_total + rows[n_local]].tolist()
            for kt in range(tile_k // 16):
                k16 = t * (tile_k // 16) + kt
                if 2 * k16 >= k // 8:
                    continue  # half last tile: K past the row is not read
                got = _decode_a16(
                    ring, n_local, _row_shift(rows[n_local], k), t, kt, tile_k, tile_n
                )
                wrong += sum(
                    g & _M32 != w for g, w in zip(got, want[2 * k16 : 2 * k16 + 2])
                )
            if tile_k != 128:
                continue  # the fused A4 loop runs K128 tiles (two K64 slices)
            for k_warp in range(2):
                s = 2 * t + k_warp
                if 8 * s >= k // 8:
                    continue
                for c in range(4):
                    got = _decode_a4(
                        ring,
                        n_local,
                        _row_shift(rows[n_local], k),
                        t,
                        k_warp,
                        c,
                        tile_k,
                        tile_n,
                    )
                    wrong += (got[0] != want[8 * s + c]) + (
                        got[1] != want[8 * s + c + 4]
                    )
    return wrong


@pytest.mark.parametrize("k,tile_k", GEOMETRIES)
def test_p3_ring_decode_matches_codec_at_the_stage_limit(k, tile_k):
    """A16 and A4 decode from the staged ring give prq_codec.expand_words for every
    K8 word, with the most tiles in flight that the kernel admits
    (stages - 1 <= _prq3_ring_max_lag); one more tile in flight overwrites data."""
    lag = _kernel_ring_max_lag()(P3.seed_bytes(tile_k) // 8)
    assert lag == {64: 7, 128: 3}[tile_k]
    assert _run_ring(k, tile_k, lag) == 0
    if -(-k // tile_k) > lag + 2:  # enough tiles for the worst-case row shift to occur
        assert _run_ring(k, tile_k, lag + 1) > 0


def test_p3_kernel_byte_counts_come_from_the_codec():
    """BYTE RULE: the kernel's P3 byte counts use P3.seed_bytes, never an integer
    weights-per-byte factor."""
    src = _KERNEL.read_text()
    assert "self.prq3_tile_units = P3.seed_bytes(self.tile_k) // 8" in src
    assert "self.prq3_row_units = P3.seed_bytes(size_k) // 8" in src
    assert P3.seed_bytes(128) == 48 and P3.seed_bytes(64) == 24
    assert P3.seed_bytes(2688) == 1008 and P3.seed_bytes(2688) % 48 == 0


def test_p3_explicit_w4a16_tiles_use_the_prq2_rules_and_the_window_limit():
    """moe.fused_moe._tuning: an explicit W4A16 tile/pipeline choice on P1/P3 row planes
    is checked with the prq2_r128[_w2g64] tile rules (as compile_w4a16_fused_moe maps
    them); P3 also checks stages - 1 <= _prq3_ring_max_lag."""
    from b12x.moe.fused_moe._tuning import _w4a16_tile_scale_format

    assert _w4a16_tile_scale_format("prq3_r128") == ("prq2_r128", True)
    assert _w4a16_tile_scale_format("prq3_r128_w2g64") == ("prq2_r128_w2g64", True)
    assert _w4a16_tile_scale_format("prq1_r128") == ("prq2_r128", False)
    assert _w4a16_tile_scale_format("prq2_r128") == ("prq2_r128", False)
    assert _w4a16_tile_scale_format(None) == ("e4m3_k16", False)
    src = " ".join((_KERNEL.parents[3] / "fused_moe/_tuning.py").read_text().split())
    src = src.replace("( ", "(").replace(" )", ")")
    assert "stages - 1 > _prq3_ring_max_lag(P3.seed_bytes(tile_k) // 8)" in src
    lag = _kernel_ring_max_lag()
    assert lag(P3.seed_bytes(128) // 8) == 3 and lag(P3.seed_bytes(64) // 8) == 7
