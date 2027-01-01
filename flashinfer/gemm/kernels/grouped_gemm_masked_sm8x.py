"""``grouped_gemm_nt_masked``'s compiled-kernel API on SM8x: the SM100 kernel's problem check
and tensor contract, the GEMM on the SM8x MXFP8 or FP4 path, then the kernel's epilogue in
PyTorch; rows from ``masked_m[e]`` on are left unwritten."""

import functools
from typing import Callable, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from ...cute_dsl.utils import ceil_div, cutlass_to_torch_dtype
from ...tllm_enums import (
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
    ActivationType,
)
from .grouped_gemm_masked_blackwell import (
    Sm100BlockScaledPersistentDenseGemmKernel,
    atomic_add_release_global,
)
from ...utils import round_up
from ..fp8_gemm_sm8x import _OUT, _restack, _tuned_mxfp8, _tuned_rows_fp4

_SAT = {torch.float8_e4m3fn: 448.0, torch.float8_e5m2: 57344.0}
_NAME = "grouped_gemm_nt_masked_sm8x"


def _at(t: torch.Tensor, dtype: torch.dtype, shape: Tuple[int, ...]) -> torch.Tensor:
    """What the kernel reads of ``t``: ``shape`` contiguous ``dtype`` from its first element
    (the compiled kernel takes only the data pointers)."""
    offset = t.storage_offset() * t.element_size() // dtype.itemsize
    return torch.empty(0, dtype=dtype, device=t.device).set_(
        t.untyped_storage(), offset, shape
    )


def _masked_store(dst: torch.Tensor, val: torch.Tensor, keep: torch.Tensor) -> None:
    if dst.element_size() == 1:
        dst, val = dst.view(torch.uint8), val.view(torch.uint8)
    dst.copy_(torch.where(keep, val, dst))


@cute.kernel
def _signal_kernel(addr: cutlass.Int64, value: cutlass.Int32):
    atomic_add_release_global(addr, value)


@cute.jit
def _signal_launch(addr: cutlass.Int64, value: cutlass.Int32, stream: cuda.CUstream):
    _signal_kernel(addr, value).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)


@functools.cache
def _compiled_signal(index: int) -> Callable:
    """Per device: CuTe DSL otherwise compiles for device 0's arch, and an entry for another
    arch than the DSL's default has no JIT engine until it is exported and loaded."""
    from ...fused_moe.backends.frost_low_latency.runtime import _load_cross_compiled

    major, minor = torch.cuda.get_device_capability(index)
    with torch.cuda.device(index):
        return _load_cross_compiled(
            cute.compile(
                _signal_launch,
                cutlass.Int64(0),
                cutlass.Int32(0),
                cute.runtime.make_fake_stream(),
                options=f"--gpu-arch sm_{major}{minor} --enable-tvm-ffi",
            )
        )


def _signal(addr: int, value: int, dev: torch.device) -> None:
    """The SM100 kernel's ``dst_signals`` add: ``atom.add.release.gpu`` of ``value`` at
    ``addr``, after the work before it on ``dev``'s current stream (the GEMM's)."""
    with torch.cuda.device(dev):
        _compiled_signal(torch.cuda.current_device())(
            addr, value, torch.cuda.current_stream().cuda_stream
        )


def sm8x_get_cute_dsl_compiled_masked_gemm_kernel(
    m: int,
    n: int,
    k: int,
    l: int,
    a_major: str,
    b_major: str,
    c_major: str,
    ab_dtype,
    sf_dtype,
    c_dtype,
    alpha_dtype,
    sf_vec_size: int,
    mma_tiler_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    sm_count: int,
    sm_version: str,
    num_ranks: int,
    enable_dst_signals: bool,
    enable_barrier_flag: bool,
    is_combine_fusion: bool,
    is_swap_ab: bool,
    activation_type: Optional[int],
    runtime_swiglu: bool,
    enable_alpha_up: bool,
    enable_a_per_token_scale: bool,
) -> Callable[..., torch.Tensor]:
    """``get_cute_dsl_compiled_masked_gemm_kernel`` on SM8x: the problem rejected as the SM100
    compile rejects it, else its ``tensor_api`` on the SM8x GEMMs."""
    if not Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
        ab_dtype, sf_dtype, sf_vec_size, c_dtype, mma_tiler_mn, cluster_shape_mn,
        m, n, k, l, a_major, b_major, c_major,
    ):  # fmt: skip
        raise TypeError(
            f"MaskedBatchedMatmulCuteDSL: Unsupported with {ab_dtype}, {sf_dtype}, "
            f"{sf_vec_size}, {c_dtype},  {mma_tiler_mn}, {cluster_shape_mn}, {m}, {n}, "
            f"{k}, {l}, {a_major}, {b_major}, {c_major}"
        )
    gated = activation_type is not None
    if activation_type is not None:
        if int(activation_type) != ActivationType.Swiglu.value:
            raise NotImplementedError(
                f"Unsupported fused activation {activation_type!r}; only "
                "ActivationType.Swiglu is supported"
            )
        if mma_tiler_mn != (128, 128) and mma_tiler_mn != (128, 256):
            raise ValueError(
                "Fused gated activation requires mma_tiler_mn (128, 128) or "
                f"(128, 256), got {mma_tiler_mn}"
            )
        if is_combine_fusion or is_swap_ab:
            raise ValueError(
                "Fused gated activation does not support combine fusion or swap_ab"
            )
    quantize_output = c_dtype == cutlass.Float4E2M1FN
    if quantize_output and (is_combine_fusion or is_swap_ab):
        raise ValueError("NVFP4 output does not support combine fusion or swap_ab")
    if is_combine_fusion:
        raise NotImplementedError(
            "Masked grouped GEMM combine fusion's cross-rank barrier is a multimem.red on "
            "a multicast object, which SM8x lacks"
        )
    if enable_dst_signals:
        assert l <= 8, "need to be packable into a u64"

    fp4 = ab_dtype == cutlass.Float4E2M1FN
    ab_t = torch.uint8 if fp4 else cutlass_to_torch_dtype(ab_dtype)
    c_t = cutlass_to_torch_dtype(c_dtype)
    alpha_t = (
        torch.float32 if alpha_dtype is None else cutlass_to_torch_dtype(alpha_dtype)
    )
    c_n = n // 2 if gated else n
    kb, rk = (k // 2 if fp4 else k), ceil_div(ceil_div(k, sf_vec_size), 4)
    big, small = (n, m) if is_swap_ab else (m, n)  # the rows masked (tokens), weights'
    cm, cn = cluster_shape_mn
    cta_m = mma_tiler_mn[0] // (2 if mma_tiler_mn[0] == 256 else 1)
    cta_n = mma_tiler_mn[1] // (2 if gated else 1)
    tiles = l * ceil_div(ceil_div(m, cta_m), cm) * ceil_div(ceil_div(c_n, cta_n), cn)
    nl = l  # the problem's experts (``_run`` takes a range of them)

    def tensor_api(
        a_tensor_gpu: torch.Tensor,
        b_tensor_gpu: torch.Tensor,
        sfa_tensor_gpu: torch.Tensor,
        sfb_tensor_gpu: torch.Tensor,
        masked_m_tensor_gpu: torch.Tensor,
        dst_signals_tensor_gpu: torch.Tensor,
        c_tensor_gpu: Optional[torch.Tensor] = None,
        alpha_tensor_gpu: Optional[torch.Tensor] = None,
        topk_weights_tensor_gpu: Optional[torch.Tensor] = None,
        idx_src_info_tensor_gpu: Optional[torch.Tensor] = None,
        rank_src_info_tensor_gpu: Optional[torch.Tensor] = None,
        out_ptrs_tensor_gpu: Optional[torch.Tensor] = None,
        barrier_flag_local_tensor_gpu: Optional[torch.Tensor] = None,
        barrier_flag_multicast_tensor_gpu: Optional[torch.Tensor] = None,
        alpha_up_tensor_gpu: Optional[torch.Tensor] = None,
        a_per_token_scale_tensor_gpu: Optional[torch.Tensor] = None,
        out_scale_tensor_gpu: Optional[torch.Tensor] = None,
        out_global_scale_tensor_gpu: Optional[torch.Tensor] = None,
        swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
        swiglu_beta: float = DEFAULT_SWIGLU_BETA,
        swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    ) -> torch.Tensor:
        if not runtime_swiglu and (swiglu_alpha, swiglu_beta, swiglu_limit) != (
            DEFAULT_SWIGLU_ALPHA,
            DEFAULT_SWIGLU_BETA,
            DEFAULT_SWIGLU_LIMIT,
        ):
            raise ValueError("non-default swiglu parameters need runtime_swiglu=True")
        dev = a_tensor_gpu.device
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        if sm_count < sms:  # SM8x runs the GEMM on every SM: no smaller budget
            raise ValueError(
                f"SM8x masked grouped GEMM cannot limit its SMs: sm_count {sm_count} < {sms}"
            )
        if c_tensor_gpu is None:
            if quantize_output:
                raise ValueError(
                    "NVFP4 output requires c_tensor_gpu, out_scale_tensor_gpu "
                    "and out_global_scale_tensor_gpu"
                )
            c_tensor_gpu = torch.empty(
                (l, m, c_n), dtype=c_t, device=a_tensor_gpu.device
            )
        assert enable_dst_signals == (dst_signals_tensor_gpu is not None)
        assert enable_barrier_flag == (barrier_flag_local_tensor_gpu is not None)
        assert enable_alpha_up == (alpha_up_tensor_gpu is not None)
        assert enable_a_per_token_scale == (a_per_token_scale_tensor_gpu is not None)
        assert quantize_output == (out_scale_tensor_gpu is not None)
        assert quantize_output == (out_global_scale_tensor_gpu is not None)
        args = (
            a_tensor_gpu, b_tensor_gpu, sfa_tensor_gpu, sfb_tensor_gpu,
            _at(masked_m_tensor_gpu, torch.int32, (l,)), c_tensor_gpu,
            alpha_tensor_gpu, alpha_up_tensor_gpu, a_per_token_scale_tensor_gpu,
            out_scale_tensor_gpu, out_global_scale_tensor_gpu,
            (swiglu_alpha, swiglu_beta, swiglu_limit), dev,
        )  # fmt: skip
        work = bool(l and big and small and k)
        if dst_signals_tensor_gpu is None:
            if work:
                _run(*args, 0, l)
            return c_tensor_gpu
        # Each CTA of the persistent grid adds 1 to an expert's signal once its tiles of
        # that expert and the earlier ones are stored: experts in order, then signal.
        ctas = min(sms // (cm * cn), tiles) * cm * cn
        for e in range(l):
            if work:
                _run(*args, e, 1)
            _signal(dst_signals_tensor_gpu.data_ptr() + 4 * e, ctas, dev)
        return c_tensor_gpu

    def _run(a, b, sfa, sfb, mm, c, alpha, alpha_up, token_scale, out_scale, gsf,
             swiglu, dev, e0, ne):  # fmt: skip
        """Experts ``e0 : e0 + ne`` of the problem."""
        sl = slice(e0, e0 + ne)
        A = _at(a, ab_t, (nl, m, kb) if a_major == "k" else (nl, kb, m))[sl]
        B = _at(b, ab_t, (nl, n, kb) if b_major == "k" else (nl, kb, n))[sl]
        A = A if a_major == "k" else A.transpose(1, 2).contiguous()
        B = B if b_major == "k" else B.transpose(1, 2).contiguous()
        sa = _at(sfa, torch.uint8, (nl, round_up(m, 128) * rk * 4))[sl].reshape(-1)
        sb = _at(sfb, torch.uint8, (nl, round_up(n, 128) * rk * 4))[sl].reshape(-1)
        (tok, s_tok), (wt, s_wt) = (
            ((B, sb), (A, sa)) if is_swap_ab else ((A, sa), (B, sb))
        )
        if quantize_output:
            out = _at(c, torch.uint8, (nl, m, c_n // 2))[sl]
        else:
            out = _at(c, c_t, (nl, m, c_n) if c_major == "n" else (nl, c_n, m))[sl]
            out = out if (c_major == "n") != is_swap_ab else out.transpose(1, 2)
        l, mm = ne, mm[sl]
        rows = torch.arange(big, device=dev)
        keep = (rows[None, :] < mm.view(l, 1))[..., None]
        al = None if alpha is None else _at(alpha, alpha_t, (nl,))[sl].float()

        def gemm(dst: torch.Tensor, scale: Optional[torch.Tensor]) -> None:
            """``dst`` (masked rows) ``= scale (tok @ wt^T)``, ``scale`` FP4 only."""
            if not fp4:
                st = (
                    _restack(s_tok, l, big, rk, 128, inverse=True)
                    if big % 128 and l > 1
                    else s_tok
                )
                sw = (
                    _restack(s_wt, l, small, rk, 128, inverse=True)
                    if small % 128 and l > 1
                    else s_wt
                )
                _tuned_mxfp8(_NAME, True, [tok, wt, st, sw, mm, dst])
                return
            fmt = 0 if sf_dtype == cutlass.Float8E4M3FN else 5
            x, w = tok.reshape(l * big, kb), wt
            if fmt and sf_vec_size == 16:  # 16-element blocks as 32-element MXFP4 ones
                x = torch.cat([x.view(-1, 8), torch.zeros_like(x).view(-1, 8)], 1)
                w = torch.cat([w.reshape(-1, 8), torch.zeros_like(w).view(-1, 8)], 1)
                x, w = x.view(l * big, 2 * kb), w.view(l, small, 2 * kb)
            st = (
                _restack(s_tok, l, big, rk, 128, inverse=True)
                if not fmt and big % 128 and l > 1
                else s_tok
            )
            starts = torch.arange(l, device=dev) * big
            asf_off = torch.arange(l, dtype=torch.int32, device=dev) * (
                (round_up(big, 128) - big) if fmt else 0
            )
            o2 = dst if dst.is_contiguous() else dst.contiguous()
            _tuned_rows_fp4(
                _NAME, fmt,
                [x, w, st, s_wt, starts, starts + mm.long().clamp(0, big),
                 torch.ones(l, dtype=torch.float32, device=dev) if scale is None else scale, asf_off,
                 o2.view(l * big, small)],
            )  # fmt: skip
            if o2 is not dst:
                dst.copy_(o2)

        def plain(dt: torch.dtype) -> torch.Tensor:
            """The plain epilogue's ``alpha (tok @ wt^T)`` as ``dt``."""
            if fp4 or al is None:
                v = torch.empty((l, big, small), dtype=dt, device=dev)
                gemm(v, al)
                return v
            v = torch.empty((l, big, small), dtype=torch.float32, device=dev)
            gemm(v, None)
            return (v * al.view(l, 1, 1)).to(dt)

        if not gated:
            if c_t in _OUT:
                if fp4 or al is None:
                    gemm(out, al)
                else:
                    _masked_store(out, plain(c_t), keep)
                return
            v = plain(torch.bfloat16 if quantize_output else torch.float32)
        else:
            acc = torch.empty((l, m, n), dtype=torch.float32, device=dev)
            gemm(acc, None)
            blocks = acc.view(l, m, n // 128, 2, 64)
            up = blocks[:, :, :, 0].reshape(l, m, c_n)
            gate = blocks[:, :, :, 1].reshape(l, m, c_n)
            gs = 1.0 if al is None else al.view(l, 1, 1)
            us = (
                gs if alpha_up is None else _at(alpha_up, torch.float32, (nl, 1, 1))[sl]
            )
            if token_scale is not None:
                ts = _at(token_scale, torch.float32, (nl, m, 1))[sl]
                gs, us = gs * ts, us * ts
            swiglu_alpha, swiglu_beta, swiglu_limit = swiglu
            gate = (gate * gs).clamp(max=swiglu_limit)
            up = (up * us).clamp(-swiglu_limit, swiglu_limit)
            v = gate * torch.sigmoid(swiglu_alpha * gate) * (up + swiglu_beta)
            if c_t in _OUT:
                _masked_store(out, v.to(c_t), keep)
                return
            if quantize_output:
                v = v.to(torch.bfloat16)
        if not quantize_output:  # FP8, saturating as the kernel's conversion
            _masked_store(out, v.clamp(-_SAT[c_t], _SAT[c_t]).to(c_t), keep)
            return
        from ...quantization.fp4_quantization import scaled_fp4_grouped_quantize

        q, s = scaled_fp4_grouped_quantize(
            v.contiguous(), mm, _at(gsf, torch.float32, (nl,))[sl], nvfp4_4over6=None
        )
        _masked_store(out, q.permute(2, 0, 1).view(torch.uint8), keep)
        rm, rkc = ceil_div(m, 128), ceil_div(c_n, 64)
        osf = _at(out_scale, torch.uint8, (nl, rm, rkc, 32, 4, 4))[sl]
        row = (  # (rm, 32, 4): the 128x4 atom's row rmi * 128 + r4 * 32 + r32
            torch.arange(rm, device=dev).view(rm, 1, 1) * 128
            + torch.arange(32, device=dev).view(32, 1)
            + torch.arange(4, device=dev) * 32
        )
        osf.copy_(
            torch.where(
                row.view(1, rm, 1, 32, 4, 1) < mm.view(l, 1, 1, 1, 1, 1),
                s.permute(5, 2, 4, 0, 1, 3).view(torch.uint8),
                osf,
            )
        )

    return tensor_api
