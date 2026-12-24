"""Check that SM100 CuTe-DSL GEMM kernels use an unaligned named barrier for
the TMEM-pointer synchronization reached from separate MMA and epilogue call
sites (issue #11209).

Compiles the kernels on the host (no SM100 GPU required) and inspects the
generated PTX.
"""

import re

import pytest


def _assert_unaligned_barrier(ptx: str, barrier_id: int, threads: int) -> None:
    barriers = re.findall(
        rf"\b(bar(?:rier)?(?:\.cta)?\.sync(?:\.aligned)?)\s+"
        rf"{barrier_id}, {threads};",
        ptx,
    )
    assert len(barriers) == 2, f"Expected 2 barrier sites, found {barriers}"
    assert all(b in ("barrier.sync", "barrier.cta.sync") for b in barriers), barriers


@pytest.mark.parametrize("gpu_arch", ["sm_100a", "sm_103a"])
def test_splitk_tmem_ptr_barrier_is_unaligned(gpu_arch, tmp_path):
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

    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel,
    )

    m, n, k = cute.sym_int(), cute.sym_int(), cute.sym_int()

    def matrix(dtype, shape):
        return make_fake_compact_tensor(
            dtype, shape, stride_order=(1, 0), assumed_align=16
        )

    def scales():
        return make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)

    kernel = Sm100BlockScaledSplitKGemmKernel(32, (128, 16), 2)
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

    threads = 32 * len((kernel.mma_warp_id, *kernel.epilog_warp_id))
    _assert_unaligned_barrier(compiled.__ptx__, kernel.tmem_ptr_sync_bar_id, threads)


@pytest.mark.parametrize("gpu_arch", ["sm_100a", "sm_103a"])
def test_barrier_unaligned_emits_unaligned_ptx(gpu_arch, tmp_path):
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    from cutlass import cute

    from flashinfer.cute_dsl.utils import barrier_unaligned

    @cute.kernel
    def _k():
        barrier_unaligned(barrier_id=2, number_of_threads=160)

    @cute.jit
    def _host():
        _k().launch(grid=(1, 1, 1), block=(160, 1, 1))

    compiled = cute.compile(
        _host,
        options=f"--opt-level 2 --gpu-arch {gpu_arch} --keep-ptx --dump-dir {tmp_path}",
    )
    barriers = re.findall(
        r"\b(bar(?:rier)?(?:\.cta)?\.sync(?:\.aligned)?)\s+2, 160;",
        compiled.__ptx__,
    )
    assert len(barriers) == 1
    assert barriers[0] in ("barrier.sync", "barrier.cta.sync"), barriers
