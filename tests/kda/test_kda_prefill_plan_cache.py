"""
Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
Licensed under the Apache License, Version 2.0.
https://www.apache.org/licenses/LICENSE-2.0
"""

"""KDAPrefillPlanCache: rebinding a prepared BF16 KDA launch to new addresses.

A cache hit must reproduce a freshly prepared launch bit for bit (output, FP32
state pool rows and checkpoint rows), across changing tensor addresses,
interleaved shapes and CUDA-graph capture/replay of the hit path.
"""

import gc

import pytest
import torch

from flashinfer import (
    KDAPrefillPlanCache,
    kda_prefill_supports_fp32_checkpoints,
    prepare_bf16_kda_prefill,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="KDA export requires SM100a or SM103a",
)

HEAD_DIM = 128


def _inputs(lengths, heads, *, seed, storage_extra=0):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    tokens = sum(lengths)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator)

    pool_slots = len(lengths) + 3
    offsets, cp_offsets = [0], [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
        cp_offsets.append(cp_offsets[-1] + (n + 63) // 64)
    return dict(
        q=randn(1, tokens, heads, HEAD_DIM) * 0.25,
        k=randn(1, tokens, heads, HEAD_DIM) * 0.25,
        v=randn(1, tokens, heads, HEAD_DIM) * 0.25,
        # g/beta storage may be longer than the logical token count and beta
        # may be a strided slice, as serving allocators produce.
        g=randn(1, tokens + storage_extra, heads, HEAD_DIM) * 0.25,
        beta=randn(1, tokens + storage_extra, heads + 24)[:, :, 8 : 8 + heads],
        A_log=torch.zeros(heads, device="cuda"),
        dt_bias=torch.full((heads, HEAD_DIM), -2.0, device="cuda"),
        out=torch.empty(
            1, tokens, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16
        ),
        pool=randn(pool_slots, heads, HEAD_DIM, HEAD_DIM, dtype=torch.float32) * 0.1,
        state_indices=torch.arange(len(lengths), device="cuda", dtype=torch.int32) + 1,
        cu_seqlens=torch.tensor(offsets, device="cuda", dtype=torch.int64),
        checkpoint_cu_starts=torch.tensor(cp_offsets, device="cuda", dtype=torch.int64),
        # Zero-filled so an unrequested checkpoint buffer stays comparable and
        # any stray write into it (stale pointer, out-of-bounds row) shows up.
        state_checkpoints=torch.zeros(
            (cp_offsets[-1], heads, HEAD_DIM, HEAD_DIM),
            device="cuda",
            dtype=torch.bfloat16,
        ),
        lengths=tuple(lengths),
    )


def _prepare(d, cache=None, *, checkpoints=True, lower_bound=None):
    return prepare_bf16_kda_prefill(
        d["q"],
        d["k"],
        d["v"],
        d["g"],
        d["beta"],
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        out=d["out"],
        initial_state=d["pool"],
        final_state=d["pool"],
        lower_bound=lower_bound,
        cu_seqlens=d["cu_seqlens"],
        sequence_lengths=d["lengths"],
        state_indices=d["state_indices"],
        state_checkpoints=d["state_checkpoints"] if checkpoints else None,
        checkpoint_cu_starts=d["checkpoint_cu_starts"] if checkpoints else None,
        checkpoint_every_n_tokens=64 if checkpoints else 0,
        plan_cache=cache,
    )


def _run(d, cache=None, *, checkpoints=True, lower_bound=None):
    call = _prepare(d, cache, checkpoints=checkpoints, lower_bound=lower_bound)
    call.launch()
    if cache is None:
        call.close()
    return call


def _snapshot(d):
    return (
        d["out"].clone(),
        d["pool"][d["state_indices"].long()].clone(),
        d["state_checkpoints"].clone(),
    )


def _assert_same(got, want):
    # Bit patterns, not values: NaN payloads must compare equal too.
    for name, a, b in zip(("out", "state", "checkpoints"), got, want, strict=True):
        assert torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        ), f"{name} differs after rebind"


@pytest.mark.parametrize(
    "lengths,heads,storage_extra",
    [
        ([64] * 4, 12, 0),
        ([64] * 16, 12, 16),
        ([64] * 64, 12, 0),
        ([17, 64, 65, 127, 128, 200, 255, 96], 12, 0),
        ([1024] * 4, 16, 0),
    ],
)
def test_cache_hit_matches_fresh_preparation_bitwise(lengths, heads, storage_extra):
    cache = KDAPrefillPlanCache(8)
    first = _inputs(lengths, heads, seed=1, storage_extra=storage_extra)
    second = _inputs(lengths, heads, seed=2, storage_extra=storage_extra)
    pool_before = second["pool"].clone()

    miss = _run(first, cache)
    hit = _run(second, cache)
    assert hit is miss, "same signature must reuse the prepared launch"
    assert (cache.misses, cache.hits) == (1, 1)
    got = _snapshot(second)

    second["pool"].copy_(pool_before)
    _run(second)
    _assert_same(got, _snapshot(second))

    # Rebinding back to the first address set is exact as well.
    pool_first = first["pool"].clone()
    _run(first, cache)
    got_first = _snapshot(first)
    first["pool"].copy_(pool_first)
    _run(first)
    _assert_same(got_first, _snapshot(first))


def test_cache_keys_on_sequence_lengths_and_interleaves_entries():
    cache = KDAPrefillPlanCache(8)
    short = _inputs([64] * 4, 12, seed=3)
    long = _inputs([64] * 16, 12, seed=4)
    pools = (short["pool"].clone(), long["pool"].clone())
    _run(short, cache)
    _run(long, cache)
    assert len(cache) == 2 and cache.misses == 2
    _run(short, cache)
    _run(long, cache)
    assert cache.hits == 2
    got = (_snapshot(short), _snapshot(long))
    for d, pool, want in zip((short, long), pools, got, strict=True):
        # The cached second run started from the pool the first run left
        # behind; replay the same two-step sequence without the cache.
        d["pool"].copy_(pool)
        _run(d)
        _run(d)
        _assert_same(want, _snapshot(d))


def test_repeat_call_on_unchanged_tensors_skips_the_rebind_and_stays_bitwise():
    """The same tensors, addresses and scalars as the previous hit take the memo path."""
    cache = KDAPrefillPlanCache(8)
    d = _inputs([8192], 16, seed=11)
    pool = d["pool"].clone()
    _run(d, cache)  # miss: prepare + put (bound to these tensors)
    _run(d, cache)  # hit: still bound, no rebind (memo armed)
    _run(d, cache)  # hit: memo, no rebind
    assert (cache.misses, cache.hits, cache.fast_hits) == (1, 2, 2)
    got = _snapshot(d)
    d["pool"].copy_(pool)
    for _ in range(3):
        _run(d)
    _assert_same(got, _snapshot(d))
    # A different token count on the same buffers must not take the memo.
    other = _inputs([4096], 16, seed=12)
    _run(other, cache)
    assert cache.fast_hits == 2 and cache.misses == 2
    # Coming back to the first tensors: the memo belongs to the other entry
    # now, but this entry is still bound to these tensors, so no rebind.
    _run(d, cache)
    assert cache.fast_hits == 3 and cache.hits == 3


def test_hit_with_a_fresh_output_only_repoints_the_output_and_stays_bitwise():
    """Serving allocates the output per call; the hit rebinds that input only."""
    cache = KDAPrefillPlanCache(8)
    d = _inputs([8192], 16, seed=13)
    pool = d["pool"].clone()
    _run(d, cache)
    for _ in range(3):
        d = dict(d, out=torch.empty_like(d["out"]))
        _run(d, cache)
    assert (cache.misses, cache.hits, cache.fast_hits) == (1, 3, 0)
    got = _snapshot(d)
    d["pool"].copy_(pool)
    for _ in range(4):
        _run(d)
    _assert_same(got, _snapshot(d))


@pytest.mark.parametrize("fresh", ["out", "out+rows"])
def test_apply_route_hit_with_a_fresh_output_re_encodes_its_tail_descriptors(fresh):
    """The apply-route kernels TMA-store the output tail and in-place checkpoint
    rows through prepared descriptors of CALLER storage.  A hit that moves the
    output (serving allocates it per call) must land the tail in the new buffer
    and leave the previous call's buffer untouched; before the fix the stale
    descriptors kept writing into the old storage (an intermittent illegal
    memory access in serving once that block was unmapped, silent stale output
    otherwise)."""
    cache = KDAPrefillPlanCache(8)
    # one sequence with a 200-token tail after the 8192-token main window takes
    # the split-sequence affine composite with the apply route
    d = _inputs([8392], 16, seed=17)
    d["state_checkpoints"] = torch.zeros_like(
        d["state_checkpoints"], dtype=torch.float32
    )
    pool = d["pool"].clone()
    miss = _run(d, cache)
    assert "affine" in str(miss.schedule) and "apply" in str(miss.schedule)
    previous = d
    for _ in range(3):
        previous["out"].zero_()
        previous["state_checkpoints"].zero_()
        d = dict(d, out=torch.empty_like(d["out"]))
        if fresh == "out+rows":
            d = dict(d, state_checkpoints=torch.zeros_like(d["state_checkpoints"]))
        _run(d, cache)
        torch.cuda.synchronize()
        assert not previous["out"].any(), "the previous call's output received rows"
        if fresh == "out+rows":
            assert not previous["state_checkpoints"].any(), (
                "the previous call's checkpoint rows received rows"
            )
        previous = d
    assert (cache.misses, cache.hits) == (1, 3)
    got = _snapshot(d)
    d["pool"].copy_(pool)
    d["state_checkpoints"].zero_()
    for _ in range(4):
        _run(d)
    _assert_same(got, _snapshot(d))


def test_deferred_part_rebinds_flush_before_another_hit_and_land_in_the_newest_output():
    """A composite hit defers its map/correction rebinds past the first chain kernel.

    A second hit before any launch must flush the pending set first, and the
    launch must land in the newest output only; the result stays bitwise.
    """
    cache = KDAPrefillPlanCache(8)
    d = _inputs([8192, 8192], 16, seed=23)
    pool = d["pool"].clone()
    miss = _run(d, cache)
    assert "affine" in str(miss.schedule)
    skipped = dict(d, out=torch.zeros_like(d["out"]))
    _prepare(skipped, cache)  # hit: map/correction rebinds pending, never launched
    newest = dict(d, out=torch.zeros_like(d["out"]))
    call = _prepare(newest, cache)  # hit: flushes the pending set, defers its own
    call.launch()
    assert (cache.misses, cache.hits) == (1, 2)
    assert not skipped["out"].any(), "a skipped binding received output rows"
    got = _snapshot(newest)
    # Two launches updated the in-place pool (the miss and the newest hit);
    # replay both from the original pool without the cache.
    newest["pool"].copy_(pool)
    for _ in range(2):
        _run(newest)
    _assert_same(got, _snapshot(newest))


def test_split_sequence_affine_route_caches_and_rebinds():
    # A long bounded-gate sequence without a checkpoint request takes the
    # affine split route.  Its main/map/correction part launches and the
    # composite's own caller-aliasing attributes are covered by one rebind
    # plan, so a hit on a new address set reproduces a fresh preparation.
    cache = KDAPrefillPlanCache(8)
    first = _inputs([8192], 12, seed=5)
    second = _inputs([8192], 12, seed=6)
    pool_second = second["pool"].clone()
    miss = _run(first, cache, checkpoints=False, lower_bound=-5.0)
    assert "affine" in str(miss.schedule)
    assert cache.uncacheable == 0 and len(cache) == 1
    hit = _run(second, cache, checkpoints=False, lower_bound=-5.0)
    assert hit is miss and cache.hits == 1
    got = _snapshot(second)
    second["pool"].copy_(pool_second)
    _run(second, checkpoints=False, lower_bound=-5.0)
    _assert_same(got, _snapshot(second))


@pytest.mark.parametrize("checkpoints", [True, False])
def test_long_unbounded_sequence_on_fp32_state_takes_affine_split_and_caches(
    checkpoints,
):
    # The FP32 external state pool is the serving contract: with or without a
    # checkpoint request an unbounded long sequence takes the affine split
    # (FP32 state carrier in every part), and the composite plan is cacheable
    # and rebinds bitwise onto new addresses.
    cache = KDAPrefillPlanCache(8)
    d = _inputs([8192], 12, seed=5)
    pool = d["pool"].clone()
    call = _run(d, cache, checkpoints=checkpoints)
    schedule = str(call.schedule)
    assert "affine" in schedule
    assert cache.uncacheable == 0 and len(cache) == 1
    got = _snapshot(d)
    d["pool"].copy_(pool)
    _run(d, cache, checkpoints=checkpoints)
    assert cache.hits == 1
    _assert_same(got, _snapshot(d))


def test_cache_hit_is_cuda_graph_capturable():
    cache = KDAPrefillPlanCache(8)
    d = _inputs([64] * 16, 12, seed=6)
    pool = d["pool"].clone()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        _run(d, cache)
        d["pool"].copy_(pool)
        _run(d, cache)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    d["pool"].copy_(pool)
    with torch.cuda.graph(graph, stream=side):
        _prepare(d, cache).launch()
    for name in ("q", "k", "v", "g"):
        d[name].copy_(torch.randn_like(d[name]) * 0.25)
    d["beta"].copy_(torch.randn_like(d["beta"]))
    d["pool"].copy_(pool * 2.0)
    replay_pool = d["pool"].clone()
    graph.replay()
    torch.cuda.synchronize()
    got = _snapshot(d)
    d["pool"].copy_(replay_pool)
    _run(d)
    _assert_same(got, _snapshot(d))


def test_fp32_checkpoint_probe_is_per_gate_kind():
    # The FP32 intermediate-state contract is exported for the unbounded
    # softplus gate (Kimi-Linear / Kimi-K3); bounded-gate callers keep the
    # validated BF16 checkpoint rows and the probe must say so.
    device = torch.device("cuda", torch.cuda.current_device())
    assert kda_prefill_supports_fp32_checkpoints(device) is True
    assert kda_prefill_supports_fp32_checkpoints(device, lower_bound=None) is True
    assert kda_prefill_supports_fp32_checkpoints(device, lower_bound=-5.0) is False
    d = _inputs([200, 130], 16, seed=7)
    d["state_checkpoints"] = torch.empty_like(
        d["state_checkpoints"], dtype=torch.float32
    )
    call = _run(d)
    assert "fp32_checkpoint" in str(call.schedule)
    assert torch.isfinite(d["state_checkpoints"]).all()


def test_bf16_checkpoint_rows_keep_the_bf16_carrier_on_fp32_state():
    # BF16 checkpoint rows are typed by the same specialization as the chunk
    # carrier, so an unbounded FP32-state call with BF16 rows must not select
    # the FP32-carrier body (whose FP32 row stores would overflow the rows).
    d = _inputs([64] * 4, 12, seed=8)
    call = _run(d)
    assert "fp32" not in str(call.schedule)
    assert (
        torch.isfinite(d["out"]).all() and torch.isfinite(d["state_checkpoints"]).all()
    )


@pytest.mark.parametrize(
    "lengths,checkpoints",
    [([2048], True), ([4096], False), ([8128, 64], True), ([8192], True)],
)
def test_dense_h12_beta_matches_the_strided_carrier_on_the_unbounded_gate(
    lengths, checkpoints
):
    # Serving hands beta over as a strided slice of a wider allocation; on the
    # sequential body a dense [tokens, 12] beta (token stride == heads) selects
    # the pair-packed beta TensorMap instead of the padded carrier, which the
    # affine split's parts read for both layouts.  Both layouts must be
    # exported for the unbounded gate (Kimi-Linear) and produce the same bits,
    # on the sequential body and on the affine split alike.
    d = _inputs(lengths, 12, seed=31)
    if kda_prefill_supports_fp32_checkpoints(lower_bound=None):
        d["state_checkpoints"] = torch.zeros_like(
            d["state_checkpoints"], dtype=torch.float32
        )
    pool = d["pool"].clone()
    assert d["beta"].stride(1) != 12
    _run(d, checkpoints=checkpoints)
    want = _snapshot(d)
    d["pool"].copy_(pool)
    d["beta"] = d["beta"].contiguous()
    assert d["beta"].stride(1) == 12
    _run(d, checkpoints=checkpoints)
    _assert_same(_snapshot(d), want)


@pytest.mark.parametrize(
    "lengths,heads,checkpoints",
    [
        ([8192], 4, False),
        ([8192], 8, False),
        ([8192], 12, True),
        ([2048, 8192], 16, True),
    ],
)
def test_dense_beta_takes_the_serving_windows_bitwise(lengths, heads, checkpoints):
    # Every BF16 part of the affine split runs on the serving ABI whatever the
    # beta pitch, so a dense beta (token stride == heads) takes the window
    # programs of the strided slice serving hands over: the map-fold main and,
    # on the bounded gate, the merging correction.  Both produce the same bits.
    import flashinfer.cake_kda_tf32_runtime as runtime

    device = torch.device("cuda", torch.cuda.current_device())
    d = _inputs(lengths, heads, seed=37)
    pool = d["pool"].clone()
    assert d["beta"].stride(1) != heads
    strided = _run(d, checkpoints=checkpoints, lower_bound=-5.0)
    want = _snapshot(d)
    d["pool"].copy_(pool)
    d["out"].zero_()
    d["state_checkpoints"].zero_()
    d["beta"] = d["beta"].contiguous()
    assert d["beta"].stride(1) == heads
    dense = _run(d, checkpoints=checkpoints, lower_bound=-5.0)
    schedule = str(dense.schedule)
    assert "affine" in schedule and schedule == str(strided.schedule)
    assert ("_mapfold" in schedule) == (
        runtime._chain_map_fold_enabled() and runtime._chain_map_fold_routed(device)
    )
    assert ("_correction_merge" in schedule) == (
        runtime._fused_affine_epilogue_enabled()
        and runtime._correction_merge_routed(device)
    )
    _assert_same(_snapshot(d), want)


@pytest.mark.parametrize("lengths,heads", [([8192], 4), ([4096], 16), ([4096] * 4, 4)])
def test_unbounded_dense_beta_takes_the_composite_of_the_strided_slice_bitwise(
    lengths, heads
):
    # Without checkpoint rows, an unbounded call on the FP32 pool takes the
    # composite where it beats the owner/helper split, whatever the beta pitch:
    # a dense beta runs the windows of the strided slice, with the same bits.
    d = _inputs(lengths, heads, seed=41)
    pool = d["pool"].clone()
    strided = _run(d, checkpoints=False)
    want = _snapshot(d)
    d["pool"].copy_(pool)
    d["out"].zero_()
    d["beta"] = d["beta"].contiguous()
    assert d["beta"].stride(1) == heads
    dense = _run(d, checkpoints=False)
    schedule = str(dense.schedule)
    assert "affine" in schedule and schedule == str(strided.schedule)
    _assert_same(_snapshot(d), want)


def _run_affine_epilogue(
    d, fused, monkeypatch, *, checkpoints, lower_bound, merge=True
):
    import flashinfer.cake_kda_tf32_runtime as runtime

    routed = runtime._correction_merge_routed(d["q"].device)
    monkeypatch.setattr(
        runtime, "_fused_affine_epilogue_enabled", lambda: fused, raising=True
    )
    if not merge:
        monkeypatch.setattr(
            runtime, "_correction_merge_routed", lambda device: False, raising=True
        )
    call = _run(d, checkpoints=checkpoints, lower_bound=lower_bound)
    schedule = str(call.schedule)
    assert "affine" in schedule
    # A bounded chain whose correction windows merge themselves into the
    # composite launches no epilogue kernel after them.
    merged = fused and merge and routed and lower_bound is not None
    assert ("_correction_merge" in schedule) == merged
    assert ("_fused_epilogue" in schedule) == (fused and not merged)
    return _snapshot(d)


@pytest.mark.parametrize(
    "lengths,checkpoints,lower_bound",
    [
        ([8192], True, None),
        ([8192], False, None),
        ([8192, 8192], True, None),
        ([11000, 5384], True, None),
        ([8192], False, -5.0),
        ([2048, 8192], True, -5.0),
    ],
)
def test_affine_fused_epilogue_matches_torch_epilogue_bitwise(
    monkeypatch, lengths, checkpoints, lower_bound
):
    # The fused epilogue kernel (checkpoint-row merge + scatter, output tail
    # add, final-state select/add and pool scatter) replaces ~10 torch launches
    # and must reproduce them bit for bit on every row it writes; so must the
    # bounded chain's correction windows that merge themselves (no epilogue).
    d = _inputs(lengths, 12, seed=11)
    pool = d["pool"].clone()
    want = _run_affine_epilogue(
        d, False, monkeypatch, checkpoints=checkpoints, lower_bound=lower_bound
    )
    d["pool"].copy_(pool)
    d["out"].zero_()
    d["state_checkpoints"].zero_()
    got = _run_affine_epilogue(
        d, True, monkeypatch, checkpoints=checkpoints, lower_bound=lower_bound
    )
    _assert_same(got, want)
    if lower_bound is not None:
        # The bounded chain with the epilogue kernel after its correction
        # windows (no merging build): the same bits again.
        d["pool"].copy_(pool)
        d["out"].zero_()
        d["state_checkpoints"].zero_()
        got = _run_affine_epilogue(
            d,
            True,
            monkeypatch,
            checkpoints=checkpoints,
            lower_bound=lower_bound,
            merge=False,
        )
        _assert_same(got, want)


@pytest.mark.parametrize(
    "lengths",
    [
        [3000, 13384],
        [8192, 300],
        [2000, 8192, 6192],
        [1000, 12000, 3384],
        [500, 12000, 2000, 1884],
    ],
)
def test_packed_calls_take_the_affine_split_and_cache_bitwise(lengths):
    # A pack whose longest sequence reaches the measured 8192-token break-even
    # takes the split (the sequential body's makespan is that sequence's
    # chain); non-first single-part sequences ride the zero carry the scan
    # stores at sequence boundaries.  The composite plan caches and rebinds
    # bitwise.
    cache = KDAPrefillPlanCache(8)
    d = _inputs(lengths, 16, seed=21)
    pool = d["pool"].clone()
    call = _run(d, cache)
    assert "affine" in str(call.schedule)
    assert cache.uncacheable == 0 and len(cache) == 1
    got = _snapshot(d)
    d["pool"].copy_(pool)
    _run(d, cache)
    assert cache.hits == 1
    _assert_same(got, _snapshot(d))


@pytest.mark.parametrize(
    "lengths,heads", [([16384], 16), ([16384], 12), ([8192, 8192], 16)]
)
def test_strided_qkv_views_take_the_same_route_as_dense_bitwise(lengths, heads):
    # Serving hands q / k / v over as split(dim=-1) views of one packed qkv row
    # (token pitch > heads * 128).  The affine split gate must see the same
    # route as the dense copies it used to receive, and the composite must
    # produce the same bits from the views as from dense operands.
    dense = _inputs(lengths, heads, seed=23)
    pool = dense["pool"].clone()
    dense_call = _run(dense)
    dense_got = _snapshot(dense)
    if len(lengths) == 1:
        assert "affine" in str(dense_call.schedule)

    strided = dict(dense)
    tokens = sum(lengths)
    packed = torch.zeros(
        1, tokens, 4 * heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    packed[:, :, 0:heads].copy_(dense["q"])
    packed[:, :, heads : 2 * heads].copy_(dense["k"])
    packed[:, :, 2 * heads : 3 * heads].copy_(dense["v"])
    strided["q"] = packed[:, :, 0:heads]
    strided["k"] = packed[:, :, heads : 2 * heads]
    strided["v"] = packed[:, :, 2 * heads : 3 * heads]
    assert not strided["q"].is_contiguous()
    strided["out"] = torch.empty_like(dense["out"])
    strided["state_checkpoints"] = torch.zeros_like(dense["state_checkpoints"])
    dense["pool"].copy_(pool)
    strided_call = _run(strided)
    assert str(strided_call.schedule) == str(dense_call.schedule)
    _assert_same(_snapshot(strided), dense_got)


def _packed_qkv(d, heads, *, extra=0, order=("q", "k", "v")):
    """Replace dense q / k / v with split views of one packed [T, pitch] row.

    Serving hands the export the ``split(dim=-1)`` views of the fused
    projection's conv output (token pitch 3 * H * 128 plus any allocator
    padding, dense per-token payload).  Every exported body reads that pitch
    in place through its TensorView strides; nothing is densified.  ``order``
    names the operands from the start of the row.
    """
    tokens = d["q"].shape[1]
    width = heads * HEAD_DIM
    pitch = 3 * width + extra
    packed = torch.full(
        (tokens, pitch), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    views = {}
    for index, name in enumerate(order):
        view = packed[:, index * width : (index + 1) * width]
        view.copy_(d[name][0].reshape(tokens, width))
        views[name] = view.unflatten(-1, (heads, HEAD_DIM)).unsqueeze(0)
    assert not views["q"].is_contiguous() and views["q"].stride(1) == pitch
    d = dict(d, **views)
    d["_packed"] = packed  # keep the storage alive
    return d


# Shapes that steer the automatic policy onto each body family (H12 / H16,
# BF16 checkpoint rows, bounded and unbounded gates); the strided views must
# take the same schedule as the dense operands and produce the same bits.
_STRIDED_QKV_BODY_CASES = [
    pytest.param([64] * 4, 12, True, None, 0, id="h12_short_direct_n16"),
    pytest.param(
        [17, 64, 65, 127, 128, 200, 255, 96], 12, True, None, 8, id="h12_ragged_plus8"
    ),
    pytest.param([512], 12, False, -1.0, 0, id="h12_bounded_dvsplit_m64"),
    pytest.param([447], 12, False, -1.0, 8, id="h12_bounded_dvsplit_m64_plus8"),
    pytest.param([1024] * 4, 16, True, None, 0, id="h16_direct_m128"),
    pytest.param([2048, 3073], 16, True, -1.0, 0, id="h16_bounded_long"),
    pytest.param([4096] * 4, 16, True, None, 8, id="h16_sequential_pack_plus8"),
    pytest.param([16384], 12, True, None, 0, id="h12_affine_split"),
]


@pytest.mark.parametrize(
    "lengths,heads,checkpoints,lower_bound,extra", _STRIDED_QKV_BODY_CASES
)
def test_strided_qkv_views_match_dense_bitwise_on_every_body(
    lengths, heads, checkpoints, lower_bound, extra
):
    dense = _inputs(lengths, heads, seed=31)
    pool = dense["pool"].clone()
    dense_call = _run(dense, checkpoints=checkpoints, lower_bound=lower_bound)
    dense_got = _snapshot(dense)

    strided = _packed_qkv(dense, heads, extra=extra)
    strided["out"] = torch.empty_like(dense["out"])
    strided["state_checkpoints"] = torch.zeros_like(dense["state_checkpoints"])
    dense["pool"].copy_(pool)
    strided_call = _run(strided, checkpoints=checkpoints, lower_bound=lower_bound)
    assert str(strided_call.schedule) == str(dense_call.schedule), (
        dense_call.schedule,
        strided_call.schedule,
    )
    _assert_same(_snapshot(strided), dense_got)


@pytest.mark.parametrize("heads,lengths", [(12, [512]), (12, [447]), (16, [1024])])
def test_hit_rebinds_strided_qkv_views_in_place(heads, lengths):
    """A plan-cache hit re-points the strided q / k / v views (no staging copy
    to refresh) and reproduces the fresh preparation bit for bit; refilling
    the same views with new tokens is read on the next launch as well."""
    cache = KDAPrefillPlanCache(8)
    first = _packed_qkv(_inputs(lengths, heads, seed=21), heads)
    second = _packed_qkv(_inputs(lengths, heads, seed=22), heads)
    pool_second = second["pool"].clone()
    miss = _run(first, cache, checkpoints=False, lower_bound=-1.0)
    assert "dvsplit" in str(miss.schedule), miss.schedule
    hit = _run(second, cache, checkpoints=False, lower_bound=-1.0)
    assert hit is miss and (cache.misses, cache.hits) == (1, 1)
    got = _snapshot(second)
    second["pool"].copy_(pool_second)
    _run(second, checkpoints=False, lower_bound=-1.0)
    _assert_same(got, _snapshot(second))
    third = _inputs(lengths, heads, seed=23)
    for name in ("q", "k", "v"):
        second[name].copy_(third[name])
    pool_third = second["pool"].clone()
    _run(second, cache, checkpoints=False, lower_bound=-1.0)
    assert cache.fast_hits == 1
    got = _snapshot(second)
    second["pool"].copy_(pool_third)
    _run(second, checkpoints=False, lower_bound=-1.0)
    _assert_same(got, _snapshot(second))


@pytest.mark.parametrize("heads,lengths", [(12, [512]), (16, [1024])])
def test_qkv_views_that_trade_places_in_one_row_miss_the_cache(heads, lengths):
    """The rebind plan records the q / k / v views of a packed row at their
    distances from q, and the cache key holds those distances: a row moved as
    a whole hits, and a row with k and v in each other's place misses and
    gives the bits of a fresh preparation."""
    cache = KDAPrefillPlanCache(8)
    _run(
        _packed_qkv(_inputs(lengths, heads, seed=41), heads),
        cache,
        checkpoints=False,
        lower_bound=-1.0,
    )
    moved = _packed_qkv(_inputs(lengths, heads, seed=42), heads)
    _run(moved, cache, checkpoints=False, lower_bound=-1.0)
    assert (cache.misses, cache.hits) == (1, 1)
    swapped = _packed_qkv(
        _inputs(lengths, heads, seed=43), heads, order=("q", "v", "k")
    )
    pool = swapped["pool"].clone()
    _run(swapped, cache, checkpoints=False, lower_bound=-1.0)
    assert (cache.misses, cache.hits) == (2, 1)
    got = _snapshot(swapped)
    swapped["pool"].copy_(pool)
    _run(swapped, checkpoints=False, lower_bound=-1.0)
    _assert_same(got, _snapshot(swapped))


def _head_padded_g(d, heads, *, extra=8):
    """Replace the dense g with a view into head-padded storage.

    Serving allocators may pad the gate buffer in the head dimension (token
    pitch above ``H * 128`` with a dense ``[H, 128]`` payload).  Every body
    reads the gate rows at that pitch through ``g_token_stride``; nothing is
    densified and the binding receives the view itself.
    """
    tokens = d["g"].shape[1]
    storage = torch.full(
        (1, tokens, heads + extra, HEAD_DIM),
        float("nan"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    view = storage[:, :, :heads]
    view.copy_(d["g"])
    assert not view.is_contiguous() and view.stride(1) == (heads + extra) * HEAD_DIM
    d = dict(d, g=view)
    d["_g_storage"] = storage  # keep the storage alive
    return d


@pytest.mark.parametrize(
    "lengths,heads,checkpoints,lower_bound",
    [
        pytest.param([64] * 4, 12, True, None, id="h12_short_direct_n16"),
        pytest.param([512], 12, False, -1.0, id="h12_bounded_dvsplit_m64"),
        pytest.param([1024] * 4, 16, True, None, id="h16_direct_m128"),
        pytest.param([2048, 3073], 16, True, -1.0, id="h16_bounded_long"),
        pytest.param([16384], 12, True, None, id="h12_affine_split"),
    ],
)
def test_head_padded_g_matches_dense_bitwise_on_every_body(
    lengths, heads, checkpoints, lower_bound
):
    dense = _inputs(lengths, heads, seed=37)
    pool = dense["pool"].clone()
    dense_call = _run(dense, checkpoints=checkpoints, lower_bound=lower_bound)
    dense_got = _snapshot(dense)

    padded = _head_padded_g(dense, heads)
    padded["out"] = torch.empty_like(dense["out"])
    padded["state_checkpoints"] = torch.zeros_like(dense["state_checkpoints"])
    dense["pool"].copy_(pool)
    padded_call = _run(padded, checkpoints=checkpoints, lower_bound=lower_bound)
    assert str(padded_call.schedule) == str(dense_call.schedule), (
        dense_call.schedule,
        padded_call.schedule,
    )
    _assert_same(_snapshot(padded), dense_got)


@pytest.mark.parametrize("heads,lengths", [(12, [512]), (16, [1024])])
def test_hit_rebinds_head_padded_g_in_place(heads, lengths):
    """A plan-cache hit re-points the head-padded g view (the recorded argument
    is the view, not a one-element carrier) and stays bitwise exact."""
    cache = KDAPrefillPlanCache(8)
    first = _head_padded_g(_inputs(lengths, heads, seed=43), heads)
    second = _head_padded_g(_inputs(lengths, heads, seed=44), heads)
    pool_second = second["pool"].clone()
    miss = _run(first, cache, checkpoints=False, lower_bound=-1.0)
    hit = _run(second, cache, checkpoints=False, lower_bound=-1.0)
    assert hit is miss and (cache.misses, cache.hits) == (1, 1)
    got = _snapshot(second)
    second["pool"].copy_(pool_second)
    _run(second, checkpoints=False, lower_bound=-1.0)
    _assert_same(got, _snapshot(second))


@pytest.mark.parametrize(
    "lengths", [[5461, 5461, 5462], [4096] * 4, [500] * 6 + [13384], [2048] * 8]
)
def test_packed_calls_below_the_break_even_keep_the_sequential_body(lengths):
    # Balanced packs below the 8192-token longest member, and packs beyond half
    # the SM count in sequence x head tasks, are faster on the sequential body.
    d = _inputs(lengths, 16, seed=22)
    call = _run(d)
    assert "affine" not in str(call.schedule)


def test_plan_cache_evicts_by_retained_workspace_bytes():
    # Every cached launch keeps its workspace alive (an affine composite for a
    # 16K pack with rows holds ~0.7 GiB); serving sees a new pack signature on
    # most packed forwards, so the cache is bounded in bytes as well as
    # entries and always keeps the newest launch.
    small = KDAPrefillPlanCache(8, max_bytes=1)
    a = _inputs([64] * 4, 12, seed=31)
    b = _inputs([64] * 8, 12, seed=32)
    _run(a, small)
    assert len(small) == 1 and small.bytes > 1
    _run(b, small)
    assert len(small) == 1 and small.evictions == 1
    assert _run(b, small) is not None and small.hits == 1

    roomy = KDAPrefillPlanCache(8)
    _run(a, roomy)
    _run(b, roomy)
    assert len(roomy) == 2 and roomy.evictions == 0
    assert roomy.bytes == sum(roomy._bytes.values()) > 0
    long = _inputs([16384], 16, seed=33)
    _run(long, roomy)
    # the affine composite with rows retains well under the default budget
    assert (
        0
        < roomy._bytes[next(reversed(roomy._entries))]
        < KDAPrefillPlanCache.DEFAULT_MAX_BYTES // 4
    )


def test_affine_fused_epilogue_keeps_subnormal_sums():
    # The epilogue must reproduce torch's fp32 adds bit for bit.  Built with
    # -use_fast_math (--ftz=true) it flushed subnormal sums to zero, which the
    # 346-row source-vs-export validation caught on sm_100a (four affine rows
    # differing by 4.8e-39); every operand here is a subnormal.
    from flashinfer.jit.cake_kda_affine_epilogue import load_for_device

    device = torch.device("cuda", torch.cuda.current_device())
    run = load_for_device(device).run
    heads, elems, tail_elems = 1, 128 * 128, 1024
    gen = torch.Generator(device=device).manual_seed(3)

    def subnormal(shape, dtype=torch.float32):
        return (torch.randn(shape, device=device, generator=gen) * 1e-39).to(dtype)

    def i64(values):
        return torch.tensor(values, dtype=torch.int64, device=device)

    main_rows, corr_rows = subnormal((2, elems)), subnormal((1, elems))
    out_rows = torch.zeros((2, elems), device=device)
    tail, corr_out = (
        subnormal((tail_elems,), torch.bfloat16),
        subnormal((tail_elems,), torch.bfloat16),
    )
    want_tail = (tail.float() + corr_out.float()).to(torch.bfloat16)
    main_final, corr_final = subnormal((1, elems)), subnormal((1, elems))
    final_compact = torch.zeros((1, elems), device=device)
    final_pool = torch.zeros((3, elems), device=device)
    run(
        main_rows,
        corr_rows,
        out_rows,
        i64([0, 1]),
        i64([0, 0]),
        i64([0]),
        1,
        2,
        tail,
        corr_out,
        main_final,
        corr_final,
        i64([0]),
        i64([0]),
        0,
        final_compact,
        final_pool,
        elems,
        i64([2]),
        1,
        heads,
        tail_elems,
        1,
    )
    torch.cuda.synchronize()
    want_final = main_final + corr_final
    assert (want_final != 0).any() and (want_final.abs() < 1.2e-38).all()
    assert torch.equal(out_rows[0], main_rows[0])
    assert torch.equal(out_rows[1], main_rows[1] + corr_rows[0])
    assert torch.equal(tail, want_tail)
    assert torch.equal(final_compact, want_final)
    assert torch.equal(final_pool[2], want_final[0])


@pytest.mark.parametrize("lengths", [[8192], [3000, 13384], [1000, 12000, 3384]])
def test_affine_fp32_rows_in_place_match_the_window_merge_bitwise(monkeypatch, lengths):
    # FP32 checkpoint rows of the affine composite: the main windows write the
    # caller's rows and the correction windows accumulate onto them in place
    # (red.global.add.v4.f32), replacing the staged windows plus merging
    # epilogue.  Both paths perform the same single FP32 addition per element,
    # so rows, output and final state must be bitwise identical.
    # Both arms run the correction chain: the apply route (below) reorders the
    # BF16 operators and is compared with a tolerance instead.
    d = _inputs(lengths, 16, seed=13)
    d["state_checkpoints"] = torch.zeros_like(
        d["state_checkpoints"], dtype=torch.float32
    )
    pool = d["pool"].clone()
    monkeypatch.setenv("CAKE_KDA_AFFINE_APPLY", "0")
    monkeypatch.setenv("CAKE_KDA_AFFINE_ROWS_IN_PLACE", "0")
    windows = _run(d)
    assert "affine" in str(windows.schedule) and "rows_in_place" not in str(
        windows.schedule
    )
    want = _snapshot(d)
    d["pool"].copy_(pool)
    d["out"].zero_()
    d["state_checkpoints"].zero_()
    monkeypatch.setenv("CAKE_KDA_AFFINE_ROWS_IN_PLACE", "1")
    in_place = _run(d)
    assert "rows_in_place" in str(in_place.schedule)
    assert "apply" not in str(in_place.schedule)
    _assert_same(_snapshot(d), want)
    assert torch.isfinite(d["state_checkpoints"]).all()


@pytest.mark.parametrize(
    "lengths,heads,checkpoints",
    [
        ([8192], 16, True),
        ([3000, 13384], 16, True),
        ([1000, 12000, 3384], 16, True),
        ([4096], 16, False),
        # without rows, two sequences take the composite at up to 16 tasks
        ([8192, 4096], 8, False),
    ],
)
def test_affine_apply_route_matches_the_correction_chain(
    monkeypatch, lengths, heads, checkpoints
):
    # The apply route replaces the composite's correction and map chains with
    # the exported chunk operators (pair-map producer, prefix-product chain and
    # the fused apply kernel).  Same math, different BF16 operator order: the
    # output agrees with the chain to one BF16 ulp, the FP32 pool and rows to
    # a few 1e-3 on window-boundary rows, never bitwise by construction.
    d = _inputs(lengths, heads, seed=13)
    d["state_checkpoints"] = torch.zeros_like(
        d["state_checkpoints"], dtype=torch.float32
    )
    pool = d["pool"].clone()
    monkeypatch.setenv("CAKE_KDA_AFFINE_APPLY", "0")
    chain = _run(d, checkpoints=checkpoints)
    assert "affine" in str(chain.schedule) and "apply" not in str(chain.schedule)
    want = _snapshot(d)
    d["pool"].copy_(pool)
    d["out"].zero_()
    d["state_checkpoints"].zero_()
    monkeypatch.delenv("CAKE_KDA_AFFINE_APPLY")
    apply = _run(d, checkpoints=checkpoints)
    assert "apply" in str(apply.schedule)
    got = _snapshot(d)
    for name, a, b in zip(("out", "state", "checkpoints"), got, want, strict=True):
        assert torch.isfinite(a).all(), name
        torch.testing.assert_close(a.float(), b.float(), atol=1e-2, rtol=1e-2, msg=name)


def test_plan_cache_accounting_never_queries_the_allocator(monkeypatch):
    # ``torch.cuda.memory_allocated`` flattens the allocator's stats tree in
    # Python; with hundreds of captured CUDA graphs in a serving process that
    # took ~150 ms per call, i.e. two GPU-idle stalls per prefill step.  The
    # retained-bytes accounting must come from the launch's own tensors.
    def _forbidden(*args, **kwargs):
        raise AssertionError("plan cache accounting queried the CUDA allocator")

    monkeypatch.setattr(torch.cuda, "memory_allocated", _forbidden)
    monkeypatch.setattr(torch.cuda, "memory_stats", _forbidden)
    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", _forbidden)
    cache = KDAPrefillPlanCache(8)
    for lengths, seed in (([64] * 4, 41), ([16384], 42)):
        d = _inputs(lengths, 12 if len(lengths) > 1 else 16, seed=seed)
        monkeypatch.undo()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        monkeypatch.setattr(torch.cuda, "memory_allocated", _forbidden)
        monkeypatch.setattr(torch.cuda, "memory_stats", _forbidden)
        monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", _forbidden)
        entries = len(cache)
        _run(d, cache)
        assert len(cache) == entries + 1
        monkeypatch.undo()
        retained = torch.cuda.memory_allocated() - before
        # every owned storage is counted once and nothing the caller owns is
        # counted; the allocator delta also includes rounding and the run's
        # transient scratch, so it bounds the accounting from above
        assert 0 < cache._bytes[next(reversed(cache._entries))] <= retained


# Routes whose launch() replays a stored launch sequence: the split-sequence
# composite (bounded gate: window-map chain with the fused epilogue; unbounded
# gate with FP32 rows: the apply route) and a single fused kernel.
_STORED_LAUNCH_ROUTES = {
    "affine_chain": dict(lengths=[8192], heads=12, lower_bound=-5.0, fp32_rows=False),
    "affine_apply": dict(lengths=[8392], heads=16, lower_bound=None, fp32_rows=True),
    "single_kernel": dict(
        lengths=[1024] * 4, heads=16, lower_bound=None, fp32_rows=False
    ),
}


def _route_inputs(route, seed):
    spec = _STORED_LAUNCH_ROUTES[route]
    d = _inputs(spec["lengths"], spec["heads"], seed=seed)
    if spec["fp32_rows"]:
        d["state_checkpoints"] = torch.zeros_like(
            d["state_checkpoints"], dtype=torch.float32
        )
    return d, spec["lower_bound"]


def _assert_route(call, route):
    schedule = str(call.schedule)
    if route == "single_kernel":
        assert "affine" not in schedule, schedule
    else:
        assert "affine" in schedule, schedule
        assert ("apply" in schedule) == (route == "affine_apply"), schedule


@pytest.mark.parametrize("route", sorted(_STORED_LAUNCH_ROUTES))
def test_hit_on_new_tensors_after_a_stored_launch_reads_only_the_new_tensors(route):
    """The stored launch sequence of a binding must never outlive a rebind.

    Two launches on the first tensors store and replay the launch sequence; a
    hit on a complete new tensor set (every input, output, pool and row buffer
    moved, all contents different) must read and write only the new tensors,
    leave the first set untouched, and reproduce an uncached run bitwise.
    """
    cache = KDAPrefillPlanCache(8)
    first, lower_bound = _route_inputs(route, seed=31)
    second, _ = _route_inputs(route, seed=32)
    call = _run(first, cache, lower_bound=lower_bound)
    _assert_route(call, route)
    _run(first, cache, lower_bound=lower_bound)  # replays the stored sequence
    torch.cuda.synchronize()
    first_after = _snapshot(first)
    first_pool = first["pool"].clone()
    pool_second = second["pool"].clone()
    assert _run(second, cache, lower_bound=lower_bound) is call  # rebind
    _run(second, cache, lower_bound=lower_bound)  # stored sequence of the new binding
    assert (cache.misses, cache.hits) == (1, 3)
    torch.cuda.synchronize()
    _assert_same(first_after, _snapshot(first))
    assert torch.equal(first_pool.view(torch.uint8), first["pool"].view(torch.uint8))
    got = _snapshot(second)
    second["pool"].copy_(pool_second)
    second["state_checkpoints"].zero_()
    for _ in range(2):
        _run(second, lower_bound=lower_bound)
    _assert_same(got, _snapshot(second))


@pytest.mark.parametrize("route", sorted(_STORED_LAUNCH_ROUTES))
def test_stored_launch_runs_on_the_callers_current_stream(route):
    """A launch sequence stored on one stream is issued on the caller's current stream.

    The second launch runs on a side stream behind a long sleep and an input
    update queued on that stream; issued anywhere else it would read the old
    input before the update lands.
    """
    cache = KDAPrefillPlanCache(8)
    d, lower_bound = _route_inputs(route, seed=33)
    pool = d["pool"].clone()
    old_q = d["q"].clone()
    new_q = torch.randn_like(old_q) * 0.25
    call = _run(d, cache, lower_bound=lower_bound)  # stores the sequence
    _assert_route(call, route)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(50_000_000)
        d["q"].copy_(new_q)
        assert _prepare(d, cache, lower_bound=lower_bound) is call
        call.launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    assert cache.fast_hits >= 1
    got = _snapshot(d)
    d["pool"].copy_(pool)
    d["state_checkpoints"].zero_()
    d["q"].copy_(old_q)
    _run(d, lower_bound=lower_bound)
    d["q"].copy_(new_q)
    _run(d, lower_bound=lower_bound)
    _assert_same(got, _snapshot(d))


@pytest.mark.parametrize("captured", ["cache_hit", "prepared_launch"])
@pytest.mark.parametrize("route", sorted(_STORED_LAUNCH_ROUTES))
def test_stored_launch_graph_replays_new_tensor_contents(route, captured):
    """CUDA-graph capture of a launch whose sequence is already stored.

    ``cache_hit`` captures a plan-cache hit (descriptors re-encoded inside the
    graph); ``prepared_launch`` captures launch() of the already obtained
    prepared object.  Replays after new input contents and a new pool state
    reproduce an uncached run bitwise, twice.
    """
    cache = KDAPrefillPlanCache(8)
    d, lower_bound = _route_inputs(route, seed=34)
    pool = d["pool"].clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call = _run(d, cache, lower_bound=lower_bound)
        d["pool"].copy_(pool)
        _run(d, cache, lower_bound=lower_bound)  # replays the stored sequence
    torch.cuda.current_stream().wait_stream(side)
    _assert_route(call, route)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        if captured == "cache_hit":
            _prepare(d, cache, lower_bound=lower_bound).launch()
        else:
            call.launch()
    for scale in (2.0, 0.5):
        for name in ("q", "k", "v", "g"):
            d[name].copy_(torch.randn_like(d[name]) * 0.25)
        d["beta"].copy_(torch.randn_like(d["beta"]))
        d["pool"].copy_(pool * scale)
        d["state_checkpoints"].zero_()
        replay_pool = d["pool"].clone()
        graph.replay()
        torch.cuda.synchronize()
        got = _snapshot(d)
        d["pool"].copy_(replay_pool)
        d["state_checkpoints"].zero_()
        _run(d, lower_bound=lower_bound)
        _assert_same(got, _snapshot(d))
    # The eager path still replays its stored sequence after the capture.
    d["pool"].copy_(pool)
    d["state_checkpoints"].zero_()
    call.launch()
    torch.cuda.synchronize()
    got = _snapshot(d)
    d["pool"].copy_(pool)
    d["state_checkpoints"].zero_()
    _run(d, lower_bound=lower_bound)
    _assert_same(got, _snapshot(d))


@pytest.mark.parametrize("route", [*sorted(_STORED_LAUNCH_ROUTES), "mixed_length"])
def test_released_launch_frees_the_tensors_its_launch_sequence_exported(route):
    """``release_other_inputs`` lets go of every caller tensor of a launch,
    also of those its stored launch sequence exported for reuse.

    The second launch of a binding stores the sequence with tvm-ffi exports of
    the tensors (the parts of a mixed-length split store theirs on the first);
    a launch of another structure then releases the first launch, whose tensors
    are freed when the caller drops them.
    """
    cache = KDAPrefillPlanCache(8)
    if route == "mixed_length":
        # The 33 + 1025-token H12 split of test_bf16_one_wave_route.py.
        first, lower_bound = _inputs([33, 1025], 12, seed=35), -5.0
        first["beta"] = first["beta"].contiguous()
    else:
        first, lower_bound = _route_inputs(route, seed=35)
    call = _run(first, cache, lower_bound=lower_bound)
    if route == "mixed_length":
        assert str(call.schedule).startswith("mixlen"), call.schedule
    else:
        _assert_route(call, route)
    _run(first, cache, lower_bound=lower_bound)  # stores the exported sequence
    cache.release_other_inputs(_run(_inputs([64] * 4, 12, seed=36), cache))
    torch.cuda.synchronize()
    first_bytes = sum(
        value.untyped_storage().nbytes()
        for value in first.values()
        if isinstance(value, torch.Tensor)
    )
    gc.collect()
    allocated = torch.cuda.memory_allocated()
    del first, call
    gc.collect()
    assert first_bytes > 1 << 20
    assert allocated - torch.cuda.memory_allocated() >= first_bytes
