"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import ctypes
import functools
import inspect

import pytest
import torch

import flashinfer.gemm.kernels.grouped_gemm_masked_wrapper as masked_wrapper
from flashinfer import fp4_quantize
from flashinfer.cuda_utils import checkCudaErrors, driver, nvrtc
from flashinfer.gemm import grouped_gemm_nt_masked
from flashinfer.gemm.kernels.grouped_gemm_masked_blackwell import (
    get_cute_dsl_compiled_masked_gemm_kernel,
)
from flashinfer.tllm_enums import ActivationType

# Triggers the dependent launch first, spins so the consumer reaches its prologue,
# and only then copies up to 5 device buffers in a single kernel launch (avoiding
# intermediate non-PDL stream operations that would serialize earlier writes).
_LATE_COPY_MULTI_SOURCE = r"""
extern "C" __global__ void late_copy_multi(
    char* d0, const char* s0, int n0,
    char* d1, const char* s1, int n1,
    char* d2, const char* s2, int n2,
    char* d3, const char* s3, int n3,
    char* d4, const char* s4, int n4,
    long long spin_cycles
) {
  if (threadIdx.x == 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();
  long long start = clock64();
  while (clock64() - start < spin_cycles) {
  }
  asm volatile("" ::: "memory");
  for (int i = threadIdx.x; i < n0; i += blockDim.x) d0[i] = s0[i];
  for (int i = threadIdx.x; i < n1; i += blockDim.x) d1[i] = s1[i];
  for (int i = threadIdx.x; i < n2; i += blockDim.x) d2[i] = s2[i];
  for (int i = threadIdx.x; i < n3; i += blockDim.x) d3[i] = s3[i];
  for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
}
"""
_LATE_COPY_SPIN_CYCLES = 50_000_000


@functools.cache
def _late_copy_multi_kernel(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    program = checkCudaErrors(
        nvrtc.nvrtcCreateProgram(
            _LATE_COPY_MULTI_SOURCE.encode(), b"late_copy_multi.cu", 0, [], []
        )
    )
    arch = f"--gpu-architecture=sm_{major}{minor}".encode()
    checkCudaErrors(nvrtc.nvrtcCompileProgram(program, 1, [arch]))
    cubin = bytes(checkCudaErrors(nvrtc.nvrtcGetCUBINSize(program)))
    checkCudaErrors(nvrtc.nvrtcGetCUBIN(program, cubin))
    checkCudaErrors(nvrtc.nvrtcDestroyProgram(program))
    module = checkCudaErrors(driver.cuModuleLoadData(cubin))
    return checkCudaErrors(driver.cuModuleGetFunction(module, b"late_copy_multi"))


def _late_copy_multi(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    assert 1 <= len(pairs) <= 5
    device = pairs[0][0].device
    padded: list[tuple[torch.Tensor | None, torch.Tensor | None]] = list(pairs) + [
        (None, None)
    ] * (5 - len(pairs))
    arg_values: list[int] = []
    arg_types: list[type] = []
    for dst, src in padded:
        if dst is None or src is None:
            arg_values.extend([0, 0, 0])
        else:
            assert dst.is_contiguous() and src.is_contiguous()
            nbytes = dst.numel() * dst.element_size()
            assert nbytes == src.numel() * src.element_size()
            arg_values.extend([dst.data_ptr(), src.data_ptr(), nbytes])
        arg_types.extend([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int])
    arg_values.append(_LATE_COPY_SPIN_CYCLES)
    arg_types.append(ctypes.c_longlong)

    with torch.cuda.device(device):
        kernel = _late_copy_multi_kernel(device.index)
        stream = torch.cuda.current_stream(device).cuda_stream
        checkCudaErrors(
            driver.cuLaunchKernel(
                kernel,
                1,
                1,
                1,
                128,
                1,
                1,
                0,
                stream,
                (tuple(arg_values), tuple(arg_types)),
                0,
            )
        )


def test_grouped_gemm_nt_masked_default_pdl_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sig = inspect.signature(grouped_gemm_nt_masked)
    assert sig.parameters["enable_pdl"].default is False

    # Verify SM107 (Rubin) rejects truthy enable_pdl and accepts falsy values.
    monkeypatch.setattr(masked_wrapper, "get_compute_capability", lambda _dev: (10, 7))
    monkeypatch.setattr(masked_wrapper, "get_num_sm", lambda _dev: 160)
    dummy = torch.empty(1, device="cpu")
    with pytest.raises(NotImplementedError, match="enable_pdl"):
        grouped_gemm_nt_masked(
            (dummy, dummy),
            (dummy, dummy),
            dummy,
            dummy,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            enable_pdl=True,
        )
    for falsy in (False, 0, None):
        with pytest.raises(NotImplementedError) as exc_info:
            grouped_gemm_nt_masked(
                (dummy, dummy),
                (dummy, dummy),
                dummy,
                dummy,
                ab_dtype="float4_e2m1fn",
                sf_dtype="float8_e4m3fn",
                c_dtype="bfloat16",
                sf_vec_size=16,
                is_swap_ab=True,
                enable_pdl=falsy,  # type: ignore[arg-type]
            )
        assert "enable_pdl" not in str(exc_info.value)


def test_grouped_gemm_nt_masked_pdl_chain_and_cudagraph() -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100/SM103")

    torch.manual_seed(303)
    num_experts = 8
    m_max, k, inter = 128, 1024, 512
    x_bf16 = (
        torch.randn(num_experts * m_max, k, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    w1_bf16 = (
        torch.randn(num_experts * 2 * inter, k, device="cuda", dtype=torch.bfloat16)
        * 0.05
    )
    w2_bf16 = (
        torch.randn(num_experts * k, inter, device="cuda", dtype=torch.bfloat16) * 0.05
    )

    gs = torch.ones(1, device="cuda", dtype=torch.float32)
    a_q, a_sf = fp4_quantize(x_bf16, gs, is_sf_swizzled_layout=False)
    b1_q, b1_sf = fp4_quantize(w1_bf16, gs, is_sf_swizzled_layout=True)
    b2_q, b2_sf = fp4_quantize(w2_bf16, gs, is_sf_swizzled_layout=True)

    a_q = a_q.view(num_experts, m_max, k // 2).permute(1, 2, 0)
    a_sf = a_sf.view(torch.float8_e4m3fn).view(num_experts, m_max, k // 16).contiguous()
    b1_q = b1_q.view(num_experts, 2 * inter, k // 2).permute(1, 2, 0)
    b1_sf = (
        b1_sf.view(torch.float8_e4m3fn)
        .view(num_experts, 2 * inter, k // 16)
        .contiguous()
    )
    b2_q = b2_q.view(num_experts, k, inter // 2).permute(1, 2, 0)
    b2_sf = (
        b2_sf.view(torch.float8_e4m3fn).view(num_experts, k, inter // 16).contiguous()
    )

    masked_m = torch.tensor(
        [16, 8, 32, 0, 12, 24, 4, 20], device="cuda", dtype=torch.int32
    )
    alpha = torch.full((num_experts,), 0.85, device="cuda", dtype=torch.float32)
    alpha_up = torch.full((num_experts,), 1.15, device="cuda", dtype=torch.float32)
    a2_gs = torch.full((num_experts,), 0.95, device="cuda", dtype=torch.float32)
    token_scale = (
        torch.ones((num_experts, m_max), device="cuda", dtype=torch.float32) * 1.1
    )

    def _alloc_c(n_dim: int, dtype: torch.dtype, zero: bool = False) -> torch.Tensor:
        fn = torch.zeros if zero else torch.empty
        return fn((num_experts, m_max, n_dim), device="cuda", dtype=dtype).permute(
            1, 2, 0
        )

    def _alloc_fc1_sf(zero: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        fn = torch.zeros if zero else torch.empty
        storage = fn(
            (num_experts, (m_max + 127) // 128, inter // 64, 32, 4, 4),
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        return storage, storage.permute(3, 4, 1, 5, 2, 0)

    def run_fc1(
        pdl: bool,
        out_q: torch.Tensor,
        out_sf: torch.Tensor,
        cur_masked_m: torch.Tensor = masked_m,
        cur_alpha: torch.Tensor = alpha,
        cur_alpha_up: torch.Tensor = alpha_up,
        cur_token_scale: torch.Tensor = token_scale,
        cur_a2_gs: torch.Tensor = a2_gs,
    ) -> None:
        grouped_gemm_nt_masked(
            (a_q, a_sf),
            (b1_q, b1_sf),
            out_q,
            cur_masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="float4_e2m1fn",
            sf_vec_size=16,
            alpha=cur_alpha,
            alpha_dtype="float32",
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            alpha_up=cur_alpha_up,
            a_per_token_scale=cur_token_scale,
            out_scale=out_sf,
            out_global_scale=cur_a2_gs,
            linear_sfa=True,
            enable_pdl=pdl,
        )

    alpha_3d = alpha.view(1, 1, num_experts)

    def run_fc2(
        pdl: bool,
        in_q: torch.Tensor,
        in_sf: torch.Tensor,
        out_bf16: torch.Tensor,
        cur_masked_m: torch.Tensor = masked_m,
        cur_alpha_3d: torch.Tensor = alpha_3d,
    ) -> None:
        grouped_gemm_nt_masked(
            (in_q, in_sf),
            (b2_q, b2_sf),
            out_bf16,
            cur_masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            alpha=cur_alpha_3d,
            alpha_dtype="float32",
            enable_pdl=pdl,
        )

    def run_chain(
        pdl: bool,
        cur_masked_m: torch.Tensor = masked_m,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fc1_q = _alloc_c(inter // 2, torch.uint8, zero=True)
        fc1_sf_storage, fc1_sf = _alloc_fc1_sf(zero=True)
        fc2_out = _alloc_c(k, torch.bfloat16, zero=True)
        run_fc1(pdl, fc1_q, fc1_sf, cur_masked_m=cur_masked_m)
        run_fc2(pdl, fc1_q, fc1_sf, fc2_out, cur_masked_m=cur_masked_m)
        return fc1_q, fc1_sf_storage, fc1_sf, fc2_out

    # 1. Parity between enable_pdl=False and enable_pdl=True (also pre-compiles both)
    ref_fc1_q, ref_fc1_sf_storage, ref_fc1_sf, ref = run_chain(False)
    got_fc1_q, _, _, got = run_chain(True)
    for e, m_e in enumerate(masked_m.tolist()):
        if m_e > 0:
            assert torch.equal(got_fc1_q[:m_e, :, e], ref_fc1_q[:m_e, :, e])
            assert torch.equal(got[:m_e, :, e], ref[:m_e, :, e])

    # 2. Strict PDL wait ordering tests: pre-allocate/zero all buffers and warm up
    #    NVRTC first so NO CUDA op sits between _late_copy_multi and the consumer GEMM.
    _late_copy_multi_kernel(a_q.device.index)
    delayed_masked_m = torch.zeros_like(masked_m)
    delayed_alpha = torch.full_like(alpha, 0.125)
    delayed_alpha_up = torch.full_like(alpha_up, 0.125)
    delayed_token_scale = torch.full_like(token_scale, 0.125)
    delayed_a2_gs = torch.full_like(a2_gs, 0.125)
    delayed_fc1_q = _alloc_c(inter // 2, torch.uint8, zero=True)
    delayed_fc1_sf_storage, delayed_fc1_sf = _alloc_fc1_sf(zero=True)
    torch.cuda.synchronize()

    def _unswizzle_expert_rows(
        sf_storage: torch.Tensor, e: int, rows: int
    ) -> torch.Tensor:
        return (
            sf_storage[e]
            .view(torch.uint8)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(128, inter // 16)[:rows]
        )

    # 2a. FC1 waits for delayed masked_m and all dynamic scales.
    _late_copy_multi(
        [
            (delayed_masked_m, masked_m),
            (delayed_alpha, alpha),
            (delayed_alpha_up, alpha_up),
            (delayed_token_scale, token_scale),
            (delayed_a2_gs, a2_gs),
        ]
    )
    run_fc1(
        True,
        delayed_fc1_q,
        delayed_fc1_sf,
        cur_masked_m=delayed_masked_m,
        cur_alpha=delayed_alpha,
        cur_alpha_up=delayed_alpha_up,
        cur_token_scale=delayed_token_scale,
        cur_a2_gs=delayed_a2_gs,
    )
    for e, m_e in enumerate(masked_m.tolist()):
        if m_e > 0:
            assert torch.equal(delayed_fc1_q[:m_e, :, e], ref_fc1_q[:m_e, :, e])
            assert torch.equal(
                _unswizzle_expert_rows(delayed_fc1_sf_storage, e, m_e),
                _unswizzle_expert_rows(ref_fc1_sf_storage, e, m_e),
            )

    # 2b. FC1 with valid masked_m still waits for delayed epilogue scales.
    delayed_alpha.fill_(0.125)
    delayed_alpha_up.fill_(0.125)
    delayed_token_scale.fill_(0.125)
    delayed_a2_gs.fill_(0.125)
    delayed_fc1_q.zero_()
    delayed_fc1_sf_storage.zero_()
    torch.cuda.synchronize()
    _late_copy_multi(
        [
            (delayed_alpha, alpha),
            (delayed_alpha_up, alpha_up),
            (delayed_token_scale, token_scale),
            (delayed_a2_gs, a2_gs),
        ]
    )
    run_fc1(
        True,
        delayed_fc1_q,
        delayed_fc1_sf,
        cur_masked_m=masked_m,
        cur_alpha=delayed_alpha,
        cur_alpha_up=delayed_alpha_up,
        cur_token_scale=delayed_token_scale,
        cur_a2_gs=delayed_a2_gs,
    )
    for e, m_e in enumerate(masked_m.tolist()):
        if m_e > 0:
            assert torch.equal(delayed_fc1_q[:m_e, :, e], ref_fc1_q[:m_e, :, e])

    # 2c. FC2 (standard TMA-store GEMM) waits for delayed masked_m and alpha.
    delayed_masked_m.zero_()
    delayed_alpha.fill_(0.125)
    delayed_alpha_3d = delayed_alpha.view(1, 1, num_experts)
    delayed_fc2_out = _alloc_c(k, torch.bfloat16, zero=True)
    torch.cuda.synchronize()
    _late_copy_multi([(delayed_masked_m, masked_m), (delayed_alpha, alpha)])
    run_fc2(
        True,
        ref_fc1_q,
        ref_fc1_sf,
        delayed_fc2_out,
        cur_masked_m=delayed_masked_m,
        cur_alpha_3d=delayed_alpha_3d,
    )
    for e, m_e in enumerate(masked_m.tolist()):
        if m_e > 0:
            assert torch.equal(delayed_fc2_out[:m_e, :, e], ref[:m_e, :, e])

    delayed_alpha.fill_(0.125)
    delayed_fc2_out.zero_()
    torch.cuda.synchronize()
    _late_copy_multi([(delayed_alpha, alpha)])
    run_fc2(
        True,
        ref_fc1_q,
        ref_fc1_sf,
        delayed_fc2_out,
        cur_masked_m=masked_m,
        cur_alpha_3d=delayed_alpha_3d,
    )
    for e, m_e in enumerate(masked_m.tolist()):
        if m_e > 0:
            assert torch.equal(delayed_fc2_out[:m_e, :, e], ref[:m_e, :, e])

    # 3. CUDA Graph capture and replay with dynamic masked_m (including all-zero routing)
    graph_masked_m = masked_m.clone()
    fc1_q = _alloc_c(inter // 2, torch.uint8)
    _, fc1_sf = _alloc_fc1_sf(zero=False)
    fc2_out = _alloc_c(k, torch.bfloat16, zero=True)

    def graph_body():
        run_fc1(True, fc1_q, fc1_sf, cur_masked_m=graph_masked_m)
        run_fc2(
            True,
            fc1_q,
            fc1_sf,
            fc2_out,
            cur_masked_m=graph_masked_m,
            cur_alpha_3d=alpha_3d,
        )

    graph_body()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_body()

    for counts in (
        [16, 8, 32, 0, 12, 24, 4, 20],
        [64, 0, 1, 128, 0, 33, 7, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ):
        graph_masked_m.copy_(torch.tensor(counts, device="cuda", dtype=torch.int32))
        fc2_out.zero_()
        g.replay()
        _, _, _, expected = run_chain(False, cur_masked_m=graph_masked_m)
        for e, m_e in enumerate(counts):
            if m_e > 0:
                assert torch.equal(fc2_out[:m_e, :, e], expected[:m_e, :, e])
            else:
                assert torch.count_nonzero(fc2_out[:, :, e]).item() == 0


def test_grouped_gemm_nt_masked_pdl_2cta_and_cache_normalization() -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100/SM103")

    torch.manual_seed(404)
    num_experts = 4
    m_max, n, k = 256, 256, 512
    gs = torch.ones(1, device="cuda", dtype=torch.float32)
    a_bf16 = (
        torch.randn(num_experts * m_max, k, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    b_bf16 = torch.randn(num_experts * n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    a_q, a_sf = fp4_quantize(a_bf16, gs, is_sf_swizzled_layout=True)
    b_q, b_sf = fp4_quantize(b_bf16, gs, is_sf_swizzled_layout=True)

    a_q = a_q.view(num_experts, m_max, k // 2).permute(1, 2, 0)
    a_sf = a_sf.view(torch.float8_e4m3fn).view(num_experts, m_max, k // 16).contiguous()
    b_q = b_q.view(num_experts, n, k // 2).permute(1, 2, 0)
    b_sf = b_sf.view(torch.float8_e4m3fn).view(num_experts, n, k // 16).contiguous()

    masked_m = torch.tensor([140, 0, 64, 256], device="cuda", dtype=torch.int32)
    alpha = torch.tensor([0.75, 1.0, 1.25, 0.5], device="cuda", dtype=torch.float32)
    ref_out = torch.zeros(
        (num_experts, m_max, n), device="cuda", dtype=torch.bfloat16
    ).permute(1, 2, 0)
    got_out = torch.zeros_like(ref_out)

    # 1. 2-CTA cluster path parity + strict late-producer PDL wait ordering
    for pdl, out in ((False, ref_out), (True, got_out)):
        grouped_gemm_nt_masked(
            (a_q, a_sf),
            (b_q, b_sf),
            out,
            masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            alpha=alpha.view(1, 1, num_experts),
            alpha_dtype="float32",
            mma_tiler_mn=(256, 128),
            cluster_shape_mn=(2, 1),
            enable_pdl=pdl,
        )

    for e, m_e in enumerate(masked_m.tolist()):
        if m_e > 0:
            assert torch.equal(got_out[:m_e, :, e], ref_out[:m_e, :, e])

    _late_copy_multi_kernel(a_q.device.index)
    delayed_masked_m = torch.zeros_like(masked_m)
    delayed_alpha = torch.full_like(alpha, 0.125)
    delayed_alpha_3d = delayed_alpha.view(1, 1, num_experts)
    got_out.zero_()
    torch.cuda.synchronize()
    _late_copy_multi([(delayed_masked_m, masked_m), (delayed_alpha, alpha)])
    grouped_gemm_nt_masked(
        (a_q, a_sf),
        (b_q, b_sf),
        got_out,
        delayed_masked_m,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        alpha=delayed_alpha_3d,
        alpha_dtype="float32",
        mma_tiler_mn=(256, 128),
        cluster_shape_mn=(2, 1),
        enable_pdl=True,
    )
    for e, m_e in enumerate(masked_m.tolist()):
        if m_e > 0:
            assert torch.equal(got_out[:m_e, :, e], ref_out[:m_e, :, e])

    # 2. Cache key normalization: when dst_signals disables PDL internally,
    #    enable_pdl=True must hit the same compiled cache entry as enable_pdl=False.
    dst_signals = torch.zeros(4, device="cuda", dtype=torch.int32)
    sig_out = torch.zeros_like(ref_out)
    grouped_gemm_nt_masked(
        (a_q, a_sf),
        (b_q, b_sf),
        sig_out,
        masked_m,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        dst_signals=dst_signals,
        enable_pdl=False,
    )
    info_before = get_cute_dsl_compiled_masked_gemm_kernel.cache_info()
    dst_signals.zero_()
    grouped_gemm_nt_masked(
        (a_q, a_sf),
        (b_q, b_sf),
        sig_out,
        masked_m,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        dst_signals=dst_signals,
        enable_pdl=True,
    )
    info_after = get_cute_dsl_compiled_masked_gemm_kernel.cache_info()
    assert info_after.misses == info_before.misses
    assert info_after.hits == info_before.hits + 1
