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


@pytest.mark.parametrize("gpu_arch", ["sm_100a", "sm_107a"])
def test_grouped_masked_tmem_ptr_barrier_is_unaligned(gpu_arch, monkeypatch, tmp_path):
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    import cutlass
    from cutlass import cute
    from cutlass.cute.runtime import make_fake_stream

    # Occupancy only affects the launch grid. Keep compilation independent of a GPU.
    class FakeHardwareInfo:
        @staticmethod
        def get_max_active_clusters(size):
            return 148 // size

    if gpu_arch == "sm_107a":
        from flashinfer.cute_dsl.availability import is_rubin_cute_dsl_available

        if not is_rubin_cute_dsl_available():
            pytest.skip("Requires CuTe DSL with SM107 support.")
        from flashinfer.gemm.kernels import grouped_gemm_masked_rubin as grouped

        monkeypatch.setattr(cutlass.utils, "HardwareInfo", FakeHardwareInfo)
        build = grouped.get_cute_dsl_compiled_masked_gemm_kernel_sm107
        config = dict(
            mma_tiler=(256, 128, 128),
            mma_inst_shape=(256, 128, 64),
            cluster_shape_mn=(2, 1),
        )
    else:
        from flashinfer.gemm.kernels import grouped_gemm_masked_blackwell as grouped

        monkeypatch.setattr(
            grouped, "get_max_active_clusters", FakeHardwareInfo.get_max_active_clusters
        )
        build = grouped.get_cute_dsl_compiled_masked_gemm_kernel
        config = dict(
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            sm_version="sm_100",
            num_ranks=1,
        )

    # Use the production wrapper's dummy pointers without caching a fake-stream kernel.
    compile_kernel = cute.compile
    ptx = []

    def compile_with_ptx(*args):
        compiled = compile_kernel(
            *args, options=f"--gpu-arch {gpu_arch} --keep-ptx --dump-dir {tmp_path}"
        )
        ptx.append(compiled.__ptx__)
        return compiled

    monkeypatch.setattr(grouped.cutlass_torch, "current_stream", make_fake_stream)
    monkeypatch.setattr(cute, "compile", compile_with_ptx)
    build.__wrapped__(
        m=256,
        n=256,
        k=256,
        l=2,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=None,
        sf_vec_size=32,
        sm_count=148,
        **config,
        enable_dst_signals=False,
    )
    # Barrier 2 joins one MMA warp and four epilogue warps.
    _assert_unaligned_barrier(ptx[0], barrier_id=2, threads=5 * 32)


def test_gemm_allreduce_two_shot_tmem_ptr_barrier_is_unaligned(tmp_path):
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")

    import cutlass
    from cutlass import cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    from flashinfer.cute_dsl.gemm_allreduce_two_shot import PersistentDenseGemmKernel

    m, n, k, batch = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
    a = make_fake_compact_tensor(
        cutlass.BFloat16, (m, k, batch), stride_order=(2, 0, 1), assumed_align=16
    )
    b = make_fake_compact_tensor(
        cutlass.BFloat16, (n, k, batch), stride_order=(2, 0, 1), assumed_align=16
    )
    c = make_fake_compact_tensor(
        cutlass.BFloat16, (m, n, batch), stride_order=(2, 0, 1), assumed_align=16
    )

    kernel = PersistentDenseGemmKernel(
        cutlass.Float32,
        False,
        (128, 128),
        (1, 1),
        True,
        all_reduce="none",
    )
    compiled = cute.compile(
        kernel,
        a,
        b,
        c,
        148,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--opt-level 2 --enable-tvm-ffi --gpu-arch sm_100a "
        f"--keep-ptx --dump-dir {tmp_path}",
    )

    threads = 32 * len((kernel.mma_warp_id, *kernel.epilog_warp_id))
    _assert_unaligned_barrier(compiled.__ptx__, kernel.tmem_ptr_sync_bar_id, threads)


def test_resserve_mext_fold_tmem_ptr_barrier_is_unaligned(tmp_path):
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

    from flashinfer.experimental.resserve_mext.kernel_sm100_fold import (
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
        options=f"--opt-level 2 --enable-tvm-ffi --gpu-arch sm_100a "
        f"--keep-ptx --dump-dir {tmp_path}",
    )

    threads = 32 * len((kernel.mma_warp_id, *kernel.epilog_warp_id))
    _assert_unaligned_barrier(compiled.__ptx__, kernel.tmem_ptr_sync_bar_id, threads)
