"""Compile-time literal range and PTX equivalence checks for SoftwareGridSync."""

import warnings

import pytest

pytestmark = pytest.mark.cpu_only


def test_software_grid_sync_compute_leader_delta_twos_complement():
    pytest.importorskip("cutlass")
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.helpers.software_sync import (
        SoftwareGridSync,
        _compute_leader_delta,
    )

    tag = SoftwareGridSync.finish_sum_tag
    for cta_count in (1, 2, 152, 212):
        expected_u32 = (-tag - (cta_count - 1)) & 0xFFFFFFFF
        expected_s32 = ((expected_u32 + (1 << 31)) % (1 << 32)) - (1 << 31)
        assert _compute_leader_delta(tag, cta_count).value == expected_s32


def test_software_grid_sync_emits_no_int_literal_out_of_range_warnings():
    cutlass = pytest.importorskip("cutlass")
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import Int32, Int64

    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.helpers.software_sync import (
        SoftwareGridSync,
    )

    @cute.kernel
    def sync_static_int32(addr: Int64):
        ws_ptr = cute.make_ptr(cutlass.Int32, addr, cutlass.AddressSpace.gmem)
        sync = SoftwareGridSync(barrier_id=10)
        sync._grid_counter = ws_ptr
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        sync.sync(128, Int32(212), Int32(bidx), Int32(tidx))

    @cute.kernel
    def sync_static_pyint(addr: Int64):
        ws_ptr = cute.make_ptr(cutlass.Int32, addr, cutlass.AddressSpace.gmem)
        sync = SoftwareGridSync(barrier_id=10)
        sync._grid_counter = ws_ptr
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        sync.sync(128, 152, Int32(bidx), Int32(tidx))

    @cute.kernel
    def sync_dynamic(addr: Int64, dyn_cta: Int32):
        ws_ptr = cute.make_ptr(cutlass.Int32, addr, cutlass.AddressSpace.gmem)
        sync = SoftwareGridSync(barrier_id=10)
        sync._grid_counter = ws_ptr
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        sync.sync(128, dyn_cta, Int32(bidx), Int32(tidx))

    @cute.jit
    def launch_static_int32(addr: Int64):
        sync_static_int32(addr).launch(grid=(1, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch_static_pyint(addr: Int64):
        sync_static_pyint(addr).launch(grid=(1, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch_dynamic(addr: Int64, dyn_cta: Int32):
        sync_dynamic(addr, dyn_cta).launch(grid=(1, 1, 1), block=(128, 1, 1))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cute.compile(launch_static_int32, Int64(0))
        cute.compile(launch_static_pyint, Int64(0))
        cute.compile(launch_dynamic, Int64(0), Int32(212))

    overflow_warnings = [
        w for w in caught if "TYPE_INT_LITERAL_OUT_OF_RANGE" in str(w.message)
    ]
    assert overflow_warnings == []
