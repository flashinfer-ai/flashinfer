# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The bounded FP32-pool fit of the BF16 affine split cost model (CPU; no GPU needed).

A bounded call on an FP32 state pool without checkpoint rows takes the
``lower_bound_fp32_pool`` model (``_affine_bf16_model_kind``). Its composite
estimate adds the scan of ``AFFINE_SCAN_MODEL_US``: one window per window of
the sequence with the most windows, on the scan body with the cheapest
modelled window at the call's load (``_affine_scan_body``). The rows below are
measured: CUDA-graph replays of the forced composite on each scan body, and of
the composite against the sequential body, in microseconds on B200 and GB300.
"""

import pytest

import flashinfer.cake_kda_tf32_runtime as runtime

PARTS = [
    pytest.param("sm_100a", 148, id="sm_100a-148"),
    pytest.param("sm_103a", 152, id="sm_103a-152"),
]

# (sequences, heads, scan body): the body the scan takes at a load. ``rpw`` is
# the row-per-warp body (32 CTAs of 4 state rows per sequence-head); ``band12``
# and ``band16`` are the banded bodies of head-count routes 12 and 16 (11 CTAs
# of 12 rows, 8 CTAs of 16 rows); ``split_k`` is the split-K body of the
# scan-body routes (32 CTAs of 4 rows, each window's reduction split over the
# CTA's warps). Measured scan kernel us of the forced composite, row-per-warp /
# route 12 / route 16 / split-K:
#
#   shape        B200                         GB300
#   1x8192 H4    40.6 / 49.4 / 55.9 / 21.7    37.5 / 45.8 / 52.6 / 20.4
#   1x8192 H8    36.9 / 29.0 / 32.5 / 19.8    35.1 / 28.1 / 31.8 / 18.8
#   2x4096 H8    36.1 / 22.9 / 16.8 / 17.5    37.3 / 21.9 / 17.3 / 19.0
#   1x8192 H24   33.4 / 14.7 / 17.2 / 15.7    30.2 / 13.5 / 15.6 / 14.1
#   1x8192 H32   27.5 / 11.6 / 10.3 / 12.4    25.0 / 10.9 / 9.9 / 12.4
BODIES = [
    pytest.param(1, 4, "split_k", id="1x-h4"),
    pytest.param(1, 8, "split_k", id="1x-h8"),
    pytest.param(2, 8, "band16", id="2x-h8"),
    pytest.param(1, 24, "band12", id="1x-h24"),
    pytest.param(1, 32, "band16", id="1x-h32"),
]


def _body_name(route_heads, scan_body):
    """The ``AFFINE_SCAN_MODEL_US`` key of the routes ``_affine_scan_body`` returns."""
    if scan_body is not None:
        return scan_body
    return "rpw" if route_heads is None else f"band{route_heads}"


# (lengths, heads, composite is faster). Measured composite / sequential, us,
# the composite on the scan body the model takes where it is faster, and on its
# fastest body where it is not:
#
#   shape        B200              GB300
#   1x2048 H1    63.0 / 75.2       58.5 / 71.4
#   1x2304 H4    64.5 / 83.9       61.0 / 82.5
#   1x2048 H8    62.8 / 74.6       59.2 / 71.6
#   2x2048 H8    72.8 / 76.0       67.5 / 72.7
#   4x3072 H4    89.2 / 112.4      84.3 / 107.9
#   1x2560 H16   76.4 / 91.6       70.7 / 87.0
#   1x8192 H24   210.0 / 275.7     192.7 / 260.1
#   1x1536 H8    60.5 / 59.3       57.0 / 55.8
#   2x1024 H8    63.2 / 43.7       59.4 / 41.4
#   1x2048 H32   98.8 / 77.2       92.3 / 73.2
DECISIONS = [
    pytest.param((2048,), 1, True, id="1x2048-h1"),
    pytest.param((2304,), 4, True, id="1x2304-h4"),
    pytest.param((2048,), 8, True, id="1x2048-h8"),
    pytest.param((2048,) * 2, 8, True, id="2x2048-h8"),
    pytest.param((3072,) * 4, 4, True, id="4x3072-h4"),
    pytest.param((2560,), 16, True, id="1x2560-h16"),
    pytest.param((8192,), 24, True, id="1x8192-h24"),
    pytest.param((1536,), 8, False, id="1x1536-h8"),
    pytest.param((1024,) * 2, 8, False, id="2x1024-h8"),
    pytest.param((2048,), 32, False, id="1x2048-h32"),
]


def test_model_kind_follows_the_gate_state_and_rows() -> None:
    kind = runtime._affine_bf16_model_kind
    assert (
        kind(unbounded_softplus=False, fp32_indexed_state=True, checkpoints=False)
        == "lower_bound_fp32_pool"
    )
    assert (
        kind(unbounded_softplus=False, fp32_indexed_state=True, checkpoints=True)
        == "lower_bound"
    )
    assert (
        kind(unbounded_softplus=False, fp32_indexed_state=False, checkpoints=False)
        == "lower_bound"
    )
    assert (
        kind(unbounded_softplus=True, fp32_indexed_state=True, checkpoints=False)
        == "unbounded_softplus"
    )


def test_scan_model_prices_the_routed_bodies() -> None:
    # The row-per-warp body and every banded body of the head-count routes;
    # every other term prices a body of the scan-body routes (a scan body
    # without terms is never taken).
    registry = runtime._kda_registry
    for arch, (_, windows) in runtime.AFFINE_SCAN_MODEL_US.items():
        banded = {
            f"band{heads}"
            for by_heads in registry._RENDERED_HEAD_ROUTES[arch].values()
            for heads in by_heads
        }
        scan_bodies = {
            body
            for by_body in registry._RENDERED_SCAN_BODY_ROUTES[arch].values()
            for body in by_body
        }
        assert not scan_bodies & (banded | {"rpw"}), arch
        assert banded | {"rpw"} <= set(windows), arch
        assert set(windows) <= banded | {"rpw"} | scan_bodies, arch


@pytest.mark.parametrize(("arch", "sm_count"), PARTS)
@pytest.mark.parametrize(("sequences", "heads", "body"), BODIES)
def test_scan_takes_the_measured_fastest_body(
    arch, sm_count, sequences, heads, body
) -> None:
    route_heads, scan_body, window_us = runtime._affine_scan_body(
        arch, num_sequences=sequences, num_heads=heads, sm_count=sm_count
    )
    assert _body_name(route_heads, scan_body) == body
    assert window_us is not None and window_us > 0


def test_scan_without_a_model_keeps_the_head_count() -> None:
    body = runtime._affine_scan_body
    assert body(None, num_sequences=2, num_heads=8, sm_count=148) == (8, None, None)
    assert body("sm_90a", num_sequences=1, num_heads=16, sm_count=132) == (
        16,
        None,
        None,
    )


@pytest.mark.parametrize(("arch", "sm_count"), PARTS)
def test_scan_takes_a_priced_scan_body_when_it_is_cheapest(
    monkeypatch, arch, sm_count
) -> None:
    # One sequence at 4 heads puts one CTA of every body on an SM, so a body's
    # window is its first term: with the scan-body routes naming only a probe
    # body, the row-per-warp body is the cheapest routed one. A scan body of the
    # plain scan module is priced by its name.
    monkeypatch.setattr(
        runtime._kda_registry,
        "_RENDERED_SCAN_BODY_ROUTES",
        {arch: {"cake_kda_bf16_b38d251875e94cb4aaa6": {"probe": ["program", 32]}}},
    )
    fixed, windows = runtime.AFFINE_SCAN_MODEL_US[arch]
    first, further = windows["rpw"]
    load = dict(num_sequences=1, num_heads=4, sm_count=sm_count)

    # Without terms the scan body is never taken.
    assert "probe" not in windows
    assert runtime._affine_scan_body(arch, **load) == (None, None, first)
    # Cheaper than every other body: taken through its scan-body route.
    priced = {**windows, "probe": (first - 0.25, further)}
    monkeypatch.setitem(runtime.AFFINE_SCAN_MODEL_US, arch, (fixed, priced))
    route_heads, scan_body, window_us = runtime._affine_scan_body(arch, **load)
    assert (route_heads, scan_body) == (None, "probe")
    assert window_us == pytest.approx(first - 0.25)
    # A tie keeps the row-per-warp body, the first one.
    tied = {**windows, "probe": (first, further)}
    monkeypatch.setitem(runtime.AFFINE_SCAN_MODEL_US, arch, (fixed, tied))
    assert runtime._affine_scan_body(arch, **load) == (None, None, first)
    # At a load where a banded body is cheaper, the banded body stays.
    load = dict(num_sequences=1, num_heads=32, sm_count=sm_count)
    monkeypatch.setitem(runtime.AFFINE_SCAN_MODEL_US, arch, (fixed, priced))
    assert runtime._affine_scan_body(arch, **load)[:2] == (16, None)


@pytest.mark.parametrize(("arch", "sm_count"), PARTS)
@pytest.mark.parametrize(("lengths", "heads", "composite"), DECISIONS)
def test_fp32_pool_model_picks_the_measured_faster_schedule(
    arch, sm_count, lengths, heads, composite
) -> None:
    estimate = runtime._affine_bf16_split_estimate_us(
        sequence_lengths=lengths,
        num_heads=heads,
        sm_count=sm_count,
        checkpoints=False,
        gate_kind="lower_bound_fp32_pool",
        gpu_arch=arch,
    )
    assert estimate is not None
    composite_us, sequential_us = estimate
    assert (composite_us < sequential_us) == composite, estimate


@pytest.mark.parametrize(("arch", "sm_count"), PARTS)
def test_unscanned_kinds_keep_their_estimates(arch, sm_count) -> None:
    # The fixed part of the other kinds covers their scan: one wave of 8-chunk
    # windows costs the fixed part plus eight window chunks.
    for kind in ("lower_bound", "unbounded_softplus"):
        assert kind not in runtime.AFFINE_SCANNED_MODEL_KINDS
        fixed, per_chunk, _, _ = runtime.AFFINE_BF16_COST_MODEL_US[(arch, kind)]
        estimate = runtime._affine_bf16_split_estimate_us(
            sequence_lengths=(2048,),
            num_heads=8,
            sm_count=sm_count,
            checkpoints=False,
            gate_kind=kind,
            gpu_arch=arch,
        )
        assert estimate is not None
        assert estimate[0] == pytest.approx(fixed + 8 * per_chunk)
