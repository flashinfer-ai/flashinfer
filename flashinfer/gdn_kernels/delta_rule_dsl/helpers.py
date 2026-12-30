import contextlib
import ctypes
import functools
from dataclasses import dataclass

import torch
import cutlass
import cutlass.cute as cute
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
from cutlass.cute import core as cute_core
from cutlass.cute.atom import Trait, make_atom
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cute.typing import Shape
from cutlass.cutlass_dsl import T
from cutlass._mlir.dialects import llvm


def round_down(a: int, b: int) -> int:
    return (a // b) * b


def state_dtype_to_cutlass(dtype: torch.dtype) -> type[cutlass.Numeric]:
    state_dtypes = {
        torch.float32: cutlass.Float32,
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.float8_e5m2: cutlass.Float8E5M2,
    }
    if dtype not in state_dtypes:
        raise ValueError(
            f"Unsupported state dtype {dtype}, expected float32, bfloat16, "
            "float16, float8_e4m3fn, or float8_e5m2"
        )
    return state_dtypes[dtype]


@dataclass(frozen=True)
class WarpMmaTF32Op(warp.WarpMmaOp):
    shape_mnk: Shape

    def __post_init__(self) -> None:
        if self.shape_mnk != (16, 8, 8):
            raise ValueError(
                f"WarpMmaTF32Op only supports (16, 8, 8), got {self.shape_mnk}"
            )

    def _make_trait(self, *, loc=None, ip=None, **kwargs):
        shape_mnk = cute_core._pack_shape(self.shape_mnk, loc=loc, ip=ip)
        ty = _cute_nvgpu_ir.MmaAtomSM80Type.get(
            shape_mnk.type.attribute,
            cutlass.TFloat32.mlir_type,
            cutlass.TFloat32.mlir_type,
            cutlass.Float32.mlir_type,
        )
        return WarpMmaTF32Trait(make_atom(ty, loc=loc, ip=ip))

    def _verify_fragment_A(self, input, *, loc=None, ip=None):
        return True

    def _verify_fragment_B(self, input, *, loc=None, ip=None):
        return True


class WarpMmaTF32Trait(Trait):
    pass


class TF32:
    @staticmethod
    @cute.jit
    def round_to_tf32_f32(value: cutlass.Float32) -> cutlass.Float32:
        bits = llvm.inline_asm(
            T.i32(),
            [value.ir_value()],
            "cvt.rz.tf32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return cutlass.Float32(llvm.bitcast(T.f32(), bits))

    @staticmethod
    @cute.jit
    def convert_fp32_to_tf32_residual(tensor: cute.Tensor):
        residual = cute.make_rmem_tensor_like(tensor, cutlass.Float32)
        for i in cutlass.range_constexpr(cute.size(residual)):
            value = tensor[i]
            residual[i] = value - TF32.round_to_tf32_f32(value)
        return cute.recast_tensor(residual, cutlass.TFloat32)

    @staticmethod
    @cute.jit
    def convert_tf32_c_to_kpermuted_a(tCrC: cute.Tensor, tCrA: cute.Tensor):
        for i in cutlass.range(cute.size(tCrA), unroll_full=True):
            tCrA[i] = tCrC[i]
        for m in cutlass.range_constexpr(cute.size(tCrA, mode=[1])):
            for k in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                tmp = tCrA[(1, 0), m, k]
                tCrA[(1, 0), m, k] = tCrA[(0, 1), m, k]
                tCrA[(0, 1), m, k] = tmp

    @staticmethod
    @cute.jit
    def load_tf32_kpermuted_b(
        tCrB: cute.Tensor,
        sB_NK: cute.Tensor,
        lane_idx: cutlass.Int32,
    ):
        sB_8x8 = cute.flat_divide(sB_NK, (8, 8))
        n = lane_idx // 4
        k = lane_idx - n * 4
        for iter_n in cutlass.range_constexpr(cute.size(tCrB, mode=[1])):
            for iter_k in cutlass.range_constexpr(cute.size(tCrB, mode=[2])):
                tCrB[0, iter_n, iter_k] = sB_8x8[n, k * 2, iter_n, iter_k]
                tCrB[1, iter_n, iter_k] = sB_8x8[n, k * 2 + 1, iter_n, iter_k]


@cute.jit
def select_tensor_10(t: cute.Tensor) -> cute.Tensor:
    """select_tensor<1,0>: swap first two modes of a 2-D tensor."""
    return cute.make_tensor(
        t.iterator.align(t.iterator.max_alignment),
        cute.make_layout(
            (t.layout.shape[1], t.layout.shape[0]) + t.layout.shape[2:],
            stride=(t.layout.stride[1], t.layout.stride[0]) + t.layout.stride[2:],
        ),
    )


@cute.jit
def smid():
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %smid;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def tensormap_replace_global_dim_1(
    tensormap_ptr: cute.Pointer,
    new_val: cutlass.Int32,
):
    ptr_i64 = tensormap_ptr.toint().ir_value()
    llvm.inline_asm(
        None,
        [ptr_i64, new_val.ir_value()],
        "tensormap.replace.tile.global_dim.global.b1024.b32 [$0], 1, $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def tensormap_replace_global_address(
    tensormap_ptr: cute.Pointer,
    new_addr: cutlass.Int64,
):
    ptr_i64 = tensormap_ptr.toint().ir_value()
    llvm.inline_asm(
        None,
        [ptr_i64, new_addr.ir_value()],
        "tensormap.replace.tile.global_address.global.b1024.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def load_tensor_as_c(
    sTensor: cute.Tensor,
    tiled_mma,
    thread_idx: cutlass.Int32,
    c_shape,
    src_dtype,
    is_src_n_major: bool,
    dst_dtype=None,
) -> cute.Tensor:
    if cutlass.const_expr(dst_dtype is None):
        dst_dtype = src_dtype
    if cutlass.const_expr(is_src_n_major):
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), src_dtype
        )
    else:
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), src_dtype
        )
    tiled_copy = cute.make_tiled_copy_C(ldsm_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(thread_idx)
    tCrSrc = cute.make_rmem_tensor(tiled_mma.partition_shape_C(c_shape), src_dtype)
    tCrSrc_cv = thr_copy.retile(tCrSrc)
    tCsC = thr_copy.partition_S(sTensor)
    cute.copy(tiled_copy, tCsC, tCrSrc_cv)
    if cutlass.const_expr(dst_dtype is src_dtype):
        return tCrSrc
    tCrC = cute.make_rmem_tensor_like(tCrSrc, dst_dtype)
    for i in cutlass.range(cute.size(tCrC), unroll_full=True):
        tCrC[i] = dst_dtype(tCrSrc[i])
    return tCrC


@cute.jit
def load_tensor_as_a(
    sTensor: cute.Tensor,
    tiled_mma,
    thread_idx: cutlass.Int32,
    a_shape,
    src_dtype,
    is_src_k_major: bool,
    dst_dtype=None,
) -> cute.Tensor:
    if cutlass.const_expr(dst_dtype is None):
        dst_dtype = src_dtype
    if cutlass.const_expr(is_src_k_major):
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), src_dtype
        )
    else:
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), src_dtype
        )
    tiled_copy = cute.make_tiled_copy_A(ldsm_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(thread_idx)
    tArSrc = cute.make_rmem_tensor(tiled_mma.partition_shape_A(a_shape), src_dtype)
    tArSrc_cv = thr_copy.retile(tArSrc)
    tAsA = thr_copy.partition_S(sTensor)
    cute.copy(tiled_copy, tAsA, tArSrc_cv)
    if cutlass.const_expr(dst_dtype is src_dtype):
        return tArSrc
    tArA = cute.make_rmem_tensor_like(tArSrc, dst_dtype)
    for i in cutlass.range(cute.size(tArA), unroll_full=True):
        tArA[i] = dst_dtype(tArSrc[i])
    return tArA


@cute.jit
def load_tensor_as_b(
    sTensor: cute.Tensor,
    tiled_mma,
    thread_idx: cutlass.Int32,
    b_shape,
    src_dtype,
    is_src_k_major: bool,
    dst_dtype=None,
) -> cute.Tensor:
    if cutlass.const_expr(dst_dtype is None):
        dst_dtype = src_dtype
    if cutlass.const_expr(is_src_k_major):
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), src_dtype
        )
    else:
        ldsm_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), src_dtype
        )
    tiled_copy = cute.make_tiled_copy_B(ldsm_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(thread_idx)
    tBrSrc = cute.make_rmem_tensor(tiled_mma.partition_shape_B(b_shape), src_dtype)
    tBrSrc_cv = thr_copy.retile(tBrSrc)
    tBsB = thr_copy.partition_S(sTensor)
    cute.copy(tiled_copy, tBsB, tBrSrc_cv)
    if cutlass.const_expr(dst_dtype is src_dtype):
        return tBrSrc
    tBrB = cute.make_rmem_tensor_like(tBrSrc, dst_dtype)
    for i in cutlass.range(cute.size(tBrB), unroll_full=True):
        tBrB[i] = dst_dtype(tBrSrc[i])
    return tBrB


class SM80:
    @staticmethod
    @cute.jit
    def convert_c_layout_to_a_layout(c_layout, tiled_mma):
        c_frag_atom_size = cute.size(c_layout, mode=[0])
        a_frag_atom_size = cute.size(tiled_mma.tv_layout_A, mode=[1])
        ratio = a_frag_atom_size // c_frag_atom_size
        if cutlass.const_expr(ratio == 1):
            return c_layout

        divided = cute.logical_divide(c_layout, (None, None, ratio))
        frag_layout = cute.flatten(
            cute.make_layout(
                (divided.shape[0], divided.shape[2][0]),
                stride=(divided.stride[0], divided.stride[2][0]),
            )
        )
        return cute.make_layout(
            (frag_layout.shape, divided.shape[1], divided.shape[2][1]),
            stride=(
                frag_layout.stride,
                divided.stride[1],
                divided.stride[2][1],
            ),
        )

    @staticmethod
    @cute.jit
    def make_acc_into_op(acc: cute.Tensor, tiled_mma, dtype) -> cute.Tensor:
        operand = cute.make_fragment_like(
            SM80.convert_c_layout_to_a_layout(acc.layout, tiled_mma),
            dtype,
        )
        operand_as_acc = cute.make_tensor(operand.iterator, acc.layout)
        operand_as_acc.store(acc.load().to(dtype))
        return operand


class SM90:
    @staticmethod
    @cute.jit
    def wgmma_gemm(
        tiled_mma,
        C: cute.Tensor,
        A: cute.Tensor,
        B: cute.Tensor,
        accumulate: bool,
    ):
        for k_block_idx in cutlass.range(cute.size(A, mode=[2]), unroll_full=True):
            tiled_mma.set(
                warpgroup.Field.ACCUMULATE,
                accumulate or k_block_idx != 0,
            )
            cute.gemm(
                tiled_mma,
                C,
                A[None, None, k_block_idx],
                B[None, None, k_block_idx],
                C,
            )

    @staticmethod
    @cute.jit
    def wgmma_gemm_zero_acc(
        tiled_mma,
        C: cute.Tensor,
        A: cute.Tensor,
        B: cute.Tensor,
    ):
        SM90.wgmma_gemm(tiled_mma, C, A, B, False)

    @staticmethod
    @cute.jit
    def _warpgroup_fence_reg_f32(reg: cutlass.Float32) -> cutlass.Float32:
        return cutlass.Float32(
            llvm.inline_asm(
                T.f32(),
                [reg.ir_value()],
                "",
                "=f,0",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @staticmethod
    @cute.jit
    def _warpgroup_fence_reg_u32(reg: cutlass.Uint32) -> cutlass.Uint32:
        return cutlass.Uint32(
            llvm.inline_asm(
                T.i32(),
                [reg.ir_value()],
                "",
                "=r,0",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @staticmethod
    @cute.jit
    def warpgroup_fence_operand(frg: cute.Tensor):
        if cutlass.const_expr(frg.element_type is cutlass.Float32):
            f32_frg = cute.recast_tensor(frg, cutlass.Float32)
            for i in cutlass.range(cute.size(f32_frg), unroll_full=True):
                f32_frg[i] = SM90._warpgroup_fence_reg_f32(f32_frg[i])
        else:
            u32_frg = cute.recast_tensor(frg, cutlass.Uint32)
            for i in cutlass.range(cute.size(u32_frg), unroll_full=True):
                u32_frg[i] = SM90._warpgroup_fence_reg_u32(u32_frg[i])

    @staticmethod
    @cute.jit
    def convert_c_layout_to_a_layout(c_layout, operand_layout):
        return cute.make_layout(
            (
                operand_layout,
                c_layout.shape[1],
                (
                    c_layout.shape[2],
                    cute.size(c_layout, mode=[0]) // cute.size(operand_layout),
                ),
            ),
            stride=(
                c_layout.stride[0],
                c_layout.stride[1],
                (
                    c_layout.stride[2],
                    cute.size(operand_layout, mode=[2]) * c_layout.stride[0][2],
                ),
            ),
        )

    @staticmethod
    @cute.jit
    def make_acc_into_op(acc: cute.Tensor, tiled_mma, dtype) -> cute.Tensor:
        operand = cute.make_rmem_tensor_like(
            SM90.convert_c_layout_to_a_layout(
                acc.layout,
                tiled_mma.tv_layout_A.shape[1],
            ),
            dtype,
        )
        operand_as_acc = cute.make_tensor(operand.iterator, acc.layout)
        operand_as_acc.store(acc.load().to(dtype))
        return operand


_NSMID_SRC = b"""extern "C" __global__ void nsmid_probe(unsigned int* out) {
    unsigned int n;
    asm volatile("mov.u32 %0, %%nsmid;" : "=r"(n));
    *out = n;
}
"""


def _check_cuda(res):
    if res[0].value != 0:
        raise RuntimeError(f"%nsmid probe failed: {res[0]}")
    return res[1] if len(res) == 2 else None


def _cuda_device_index(device: torch.device) -> int:
    # An index-less torch.device("cuda") follows set_device(), so never key on it.
    if device.type != "cuda":
        raise ValueError(f"%nsmid probe needs a CUDA device, got {device}")
    return device.index if device.index is not None else torch.cuda.current_device()


class _TransientProbeError(RuntimeError):
    """A probe failure that may succeed on retry (for example out of memory)."""


def _build_nsmid_cubin(major: int, minor: int) -> bytes:
    # A CUBIN rather than PTX: PTX from an nvrtc newer than the driver fails to
    # JIT (CUDA_ERROR_UNSUPPORTED_PTX_VERSION).
    from cuda.bindings import nvrtc

    def check(res):
        if res[0] == nvrtc.nvrtcResult.NVRTC_ERROR_OUT_OF_MEMORY:
            raise _TransientProbeError(f"%nsmid probe compilation failed: {res[0]}")
        return _check_cuda(res)

    prog = check(nvrtc.nvrtcCreateProgram(_NSMID_SRC, b"nsmid_probe.cu", 0, [], []))
    try:
        opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
        check(nvrtc.nvrtcCompileProgram(prog, len(opts), opts))
        cubin = b" " * check(nvrtc.nvrtcGetCUBINSize(prog))
        check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    return cubin


@functools.cache
def _compile_nsmid_probe(major: int, minor: int) -> tuple[bytes, Exception | None]:
    # Deterministic compilation failures (a compile error, an unsupported
    # architecture, missing cuda.bindings) are cached so a broken toolchain is
    # not recompiled on every prefill call. A transient one (NVRTC out of
    # memory) propagates uncached and is retried on the next call.
    try:
        return _build_nsmid_cubin(major, minor), None
    except _TransientProbeError:
        raise
    except Exception as e:  # noqa: BLE001 - re-raised by probe_device_nsmid
        return b"", e


# Successful probes only, by device index. Launch-time failures (for example
# CUDA_ERROR_OUT_OF_MEMORY on the probe's allocation) may be transient and are
# retried on the next call.
_nsmid_by_device: dict[int, int] = {}


def clear_nsmid_cache() -> None:
    """Forget probed ``%nsmid`` values and compiled probes (tests only)."""
    _nsmid_by_device.clear()
    _compile_nsmid_probe.cache_clear()


def get_device_nsmid(device: torch.device) -> int:
    """Upper bound (exclusive) on ``%smid``, read on the device and cached.

    Under CUDA MPS with a reduced thread share, ``multi_processor_count`` shrinks
    but ``%smid`` still spans the physical SM ids, which ``%nsmid`` bounds.
    No host-side value is a safe substitute (``%nsmid`` may exceed the SM count
    and SM ids need not be contiguous), so a failed probe raises before prefill
    launches rather than sizing the workspace from a guess.
    """
    index = _cuda_device_index(device)
    nsmid = _nsmid_by_device.get(index)
    if nsmid is None:
        try:
            nsmid = probe_device_nsmid(torch.device("cuda", index))
        except Exception as e:
            raise RuntimeError(
                f"%nsmid probe failed on cuda:{index}; cannot size the GDN prefill "
                "tensor-map workspace safely"
            ) from e
        _nsmid_by_device[index] = nsmid
    return nsmid


def probe_device_nsmid(device: torch.device) -> int:
    """Read ``%nsmid`` with a one-thread kernel; safe under CUDA graph capture.

    The first prefill call may run inside ``torch.cuda.graph(...)``. The probe
    switches this thread to relaxed capture mode (as PyTorch's allocator does
    for ``cudaMalloc`` during capture), launches and copies on its own
    non-blocking stream, and explicitly synchronizes only that stream.
    """
    index = _cuda_device_index(device)
    cubin, error = _compile_nsmid_probe(*torch.cuda.get_device_capability(index))
    if error is not None:
        raise RuntimeError("%nsmid probe compilation failed") from error
    return _launch_nsmid_probe(index, cubin)


def _launch_nsmid_probe(index: int, cubin: bytes) -> int:
    from cuda.bindings import driver

    check = _check_cuda
    host = ctypes.c_uint32(0)
    with contextlib.ExitStack() as cleanup:
        check(driver.cuInit(0))
        cu_device = check(driver.cuDeviceGet(index))
        ctx = check(driver.cuDevicePrimaryCtxRetain(cu_device))
        cleanup.callback(driver.cuDevicePrimaryCtxRelease, cu_device)
        check(driver.cuCtxPushCurrent(ctx))
        cleanup.callback(driver.cuCtxPopCurrent)
        prev_mode = check(
            driver.cuThreadExchangeStreamCaptureMode(
                driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED
            )
        )
        cleanup.callback(driver.cuThreadExchangeStreamCaptureMode, prev_mode)
        stream = check(
            driver.cuStreamCreate(driver.CUstream_flags.CU_STREAM_NON_BLOCKING.value)
        )
        cleanup.callback(driver.cuStreamDestroy, stream)
        dptr = check(driver.cuMemAlloc(ctypes.sizeof(host)))
        cleanup.callback(driver.cuMemFree, dptr)
        module = check(driver.cuModuleLoadData(cubin))
        cleanup.callback(driver.cuModuleUnload, module)
        kernel = check(driver.cuModuleGetFunction(module, b"nsmid_probe"))
        params = ((int(dptr),), (ctypes.c_void_p,))
        check(driver.cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, stream, params, 0))
        check(
            driver.cuMemcpyDtoHAsync(
                ctypes.addressof(host), dptr, ctypes.sizeof(host), stream
            )
        )
        check(driver.cuStreamSynchronize(stream))
    return int(host.value)
