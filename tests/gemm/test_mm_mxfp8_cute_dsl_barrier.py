"""The TMEM-pointer barrier of the SM100 ``mm_mxfp8(backend="cute-dsl")`` kernel,
checked in its generated PTX.

The kernel returns correct results with either form of the barrier, so a numerical
test cannot tell them apart. The test compiles the kernel on the host (no GPU
needed) and inspects the PTX.
"""

import re

import pytest


@pytest.mark.parametrize("gpu_arch", ["sm_100a", "sm_103a"])
def test_tmem_ptr_barrier_is_unaligned(gpu_arch, tmp_path):
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")
    import cutlass
    from cutlass import cute
    from cutlass.cute.runtime import (
        make_fake_compact_tensor,
        make_fake_stream,
        make_ptr,
    )

    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    m, n, k = cute.sym_int(), cute.sym_int(), cute.sym_int()

    def matrix(dtype, shape):
        return make_fake_compact_tensor(
            dtype, shape, stride_order=(1, 0), assumed_align=16
        )

    def scales():
        return make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)

    kernel = Sm100BlockScaledPersistentDenseGemmKernel(32, (128, 128), (1, 1))
    compiled = cute.compile(
        kernel.wrapper,
        matrix(cutlass.Float8E4M3FN, (m, k)),
        matrix(cutlass.Float8E4M3FN, (n, k)),
        matrix(cutlass.BFloat16, (m, n)),
        4,
        4,
        40,
        1,
        scales(),
        scales(),
        make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4),
        148,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        False,
        options=f"--opt-level 2 --enable-tvm-ffi --gpu-arch {gpu_arch} "
        f"--keep-ptx --dump-dir {tmp_path}",
    )

    # The MMA warp and the epilogue warps reach the barrier at different
    # instructions, which `.aligned` (spelled `bar.sync` or
    # `barrier.cta.sync.aligned`) does not allow.
    threads = 32 * len((kernel.mma_warp_id, *kernel.epilog_warp_id))
    barriers = re.findall(
        rf"\b(bar(?:rier)?(?:\.cta)?\.sync(?:\.aligned)?)\s+"
        rf"{kernel.tmem_ptr_sync_bar_id}, {threads};",
        compiled.__ptx__,
    )
    assert len(barriers) == 2
    assert all(b in ("barrier.sync", "barrier.cta.sync") for b in barriers), barriers


if __name__ == "__main__":
    pytest.main([__file__])
