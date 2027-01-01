import pytest
import torch
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

import flashinfer
import flashinfer.triton
from flashinfer.utils import get_compute_capability, get_shared_bytes_per_block_optin


def torch_gemm(a, b, c, alpha, beta):
    x = torch.matmul(a, b.T)
    c = alpha * x + beta * c
    return c


def torch_addmm(a, b, c, alpha=1.0, beta=0.0):
    # Transpose b to match torch_gemm's matmul(a, b.T)
    C = torch.addmm(c, a, b.T, beta=beta, alpha=alpha)
    return C


def skip_unless_shared_memory_fits(kernel, dtype):
    # Shared memory Triton requests for the kernels' fixed 128x128x64, 3-stage
    # tiles, measured on RTX PRO 6000 (SM120) and DGX Spark (SM121) with the
    # CUDA 13.0 CI image: 96 KiB for 16-bit operands on the two non-TMA kernels,
    # 128 KiB (naive) and 144 KiB (persistent) for float32, and 128 KiB for the
    # TMA kernel, which also stages its 128x128 C tile. Those GPUs allow 99 KiB
    # per block, like SM86 and SM89, so only the first fits there; skip the rest
    # instead of failing with OutOfResources.
    if dtype == torch.float32:
        needed = 144 * 1024 if kernel == "persistent" else 128 * 1024
    else:
        needed = 128 * 1024 if kernel == "descriptor_persistent" else 96 * 1024
    available = get_shared_bytes_per_block_optin(
        torch.device("cuda", torch.cuda.current_device())
    )
    if available < needed:
        pytest.skip(
            f"{kernel} with {dtype} needs {needed // 1024} KiB of shared memory, "
            f"the GPU allows {available} bytes per block"
        )


@parametrize_product(
    {
        "M": [128, 512, 1024, 8192],
        "N": [128, 512, 1024, 8192],
        "K": [128, 512, 1024, 8192],
        "alpha": [0.5, 1.0, 2.0],
        "beta": [0.0, 0.5, 2.0],
        "num_sms": [1, 16, 64, 128, 132, 133],
        "dtype": [torch.float8_e4m3fn, torch.float16, torch.bfloat16, torch.float32],
        "EPILOGUE_SUBTILE": [True, False],  # only for descriptor persistent
    },
    regular=pairwise_product_cases,
)
def test_sm_constraint_gemm(M, N, K, alpha, beta, num_sms, dtype, EPILOGUE_SUBTILE):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    # TODO(P1): Most of these tests pass on Blackwell. We need triage these at some point.
    if compute_capability[0] != 9:
        pytest.skip("These tests are only guaranteed to work on Hopper GPUs.")

    out_dtype = dtype if dtype != torch.float8_e4m3fn else torch.bfloat16
    a = torch.randn((M, K), device="cuda", dtype=torch.float16).to(dtype)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16).to(dtype)
    b = b.T.contiguous()
    c = torch.randn((M, N), device="cuda", dtype=out_dtype)
    c_unmodified = c.clone()
    c0 = c.clone()
    c1 = c.clone()

    # torch gemm
    c_torch = torch_gemm(a.to(out_dtype), b.to(out_dtype), c.to(out_dtype), alpha, beta)

    # triton gemm: persistent
    c_persistent = flashinfer.triton.sm_constraint_gemm.gemm_persistent(
        a, b.T, c=c, alpha=alpha, beta=beta, num_sms=num_sms
    )

    # triton gemm: naive
    c_naive = flashinfer.triton.sm_constraint_gemm.gemm(
        a, b.T, c=c0, alpha=alpha, beta=beta
    )

    c_descriptor = None
    # triton gemm: descriptor persistent
    if dtype != torch.float32:
        c_descriptor = flashinfer.triton.sm_constraint_gemm.gemm_descriptor_persistent(
            a,
            b,
            c=c1,
            alpha=alpha,
            beta=beta,
            num_sms=num_sms,
            EPILOGUE_SUBTILE=EPILOGUE_SUBTILE,
        )

    torch_atol = 20.0 if out_dtype == torch.bfloat16 else 1.0

    in_place_persistent = c_persistent.data_ptr() == c.data_ptr() and torch.allclose(
        c_persistent.to(out_dtype), c.to(out_dtype)
    )
    assert in_place_persistent  # modified in place

    in_place_naive = c_naive.data_ptr() == c0.data_ptr() and torch.allclose(
        c_naive.to(out_dtype), c0.to(out_dtype)
    )
    assert in_place_naive  # modified in place

    if c_descriptor is not None:
        in_place_descriptor = (
            c_descriptor.data_ptr() == c1.data_ptr()
            and torch.allclose(c_descriptor.to(out_dtype), c1.to(out_dtype))
        )
        assert in_place_descriptor  # modified in place

    # torch results vs triton results
    torch_vs_triton_persistent = torch.allclose(
        c_torch.to(out_dtype), c_persistent.to(out_dtype), atol=torch_atol
    )
    if not torch_vs_triton_persistent:
        print_all_on_failure(
            a, b, c_unmodified, c_torch, c_naive, c_persistent, c_descriptor, out_dtype
        )
        print("compare c_torch and c_persistent")
        print_max_diff_on_failure(c_torch, c_persistent, out_dtype)
    assert torch_vs_triton_persistent  # value is correct

    if c_descriptor is not None:
        torch_vs_triton_descriptor = torch.allclose(
            c_torch.to(out_dtype), c_descriptor.to(out_dtype), atol=torch_atol
        )
        if not torch_vs_triton_descriptor:
            print_all_on_failure(
                a,
                b,
                c_unmodified,
                c_torch,
                c_naive,
                c_persistent,
                c_descriptor,
            )
            print("compare c_torch and c_descriptor")
            print_max_diff_on_failure(c_torch, c_descriptor, out_dtype)
        assert torch_vs_triton_descriptor  # value is correct

    # triton naive results vs each other
    triton_atol = 10.0 if out_dtype == torch.bfloat16 else 1.0
    naive_vs_persistent = torch.allclose(
        c_naive.to(out_dtype), c_persistent.to(out_dtype), atol=triton_atol
    )
    if not naive_vs_persistent:
        print_all_on_failure(
            a, b, c_unmodified, c_torch, c_naive, c_persistent, c_descriptor, out_dtype
        )
        print("compare c_naive and c_persistent")
        print_max_diff_on_failure(c_naive, c_persistent, out_dtype)

    assert naive_vs_persistent  # value is correct

    if c_descriptor is not None:
        descriptor_atol = 10.0 if out_dtype == torch.bfloat16 else 1.0
        naive_vs_descriptor = torch.allclose(
            c_naive.to(out_dtype), c_descriptor.to(out_dtype), atol=descriptor_atol
        )
        if not naive_vs_descriptor:
            print_all_on_failure(
                a,
                b,
                c_unmodified,
                c_torch,
                c_naive,
                c_persistent,
                c_descriptor,
            )
            print("compare c_naive and c_descriptor")
            print_max_diff_on_failure(c_naive, c_descriptor, out_dtype)

        assert naive_vs_descriptor  # value is correct


@pytest.mark.parametrize("kernel", ["naive", "persistent", "descriptor_persistent"])
@pytest.mark.parametrize("alpha", [1.0, 2.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sm_constraint_gemm_beta_zero_does_not_read_c(
    kernel, alpha, dtype, monkeypatch
):
    # When c is not passed, the wrapper allocates it with torch.empty. With
    # beta == 0 the epilogue must not read that buffer: 0.0 * NaN is NaN, so a
    # single read turns the whole result into NaN.
    if kernel == "descriptor_persistent" and dtype == torch.float32:
        pytest.skip("descriptor persistent does not support float32")
    skip_unless_shared_memory_fits(kernel, dtype)

    M = N = K = 256
    # Entries in {-1, 0, 1}: every product and partial sum is a small integer,
    # so alpha * (A @ B) is exact in all three dtypes and can be compared
    # bit-for-bit against an independent reference.
    a = torch.randint(-1, 2, (M, K), device="cuda").to(dtype)
    b = torch.randint(-1, 2, (K, N), device="cuda").to(dtype)
    reference = (alpha * torch.matmul(a.float(), b.float())).to(dtype)

    if kernel == "naive":

        def run(c):
            return flashinfer.triton.sm_constraint_gemm.gemm(a, b, c=c, alpha=alpha)

    elif kernel == "persistent":

        def run(c):
            return flashinfer.triton.sm_constraint_gemm.gemm_persistent(
                a, b, c=c, alpha=alpha
            )

    else:
        bT = b.T.contiguous()

        def run(c):
            return flashinfer.triton.sm_constraint_gemm.gemm_descriptor_persistent(
                a, bT, c=c, alpha=alpha
            )

    run(torch.zeros((M, N), device="cuda", dtype=dtype))  # warm up (compile)

    # Fill every floating-point torch.empty the wrapper makes with NaN, so the
    # output buffer is poisoned without relying on the caching allocator.
    real_empty = torch.empty

    def nan_empty(*args, **kwargs):
        t = real_empty(*args, **kwargs)
        if t.is_floating_point():
            t.fill_(float("nan"))
        return t

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", nan_empty)
        out = run(None)  # c=None, beta=0.0

    assert torch.isfinite(out).all()
    # Exactly alpha * (A @ B): nothing about the old buffer may reach the result.
    assert torch.equal(out, reference)


@pytest.mark.parametrize("kernel", ["naive", "persistent", "descriptor_persistent"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sm_constraint_gemm_beta_nonzero_reads_c(kernel, dtype):
    # The other half of the contract: with beta != 0 the epilogue still folds c
    # in. alpha = 0 zeroes the product, so the result must be exactly beta * c.
    if kernel == "descriptor_persistent" and dtype == torch.float32:
        pytest.skip("descriptor persistent does not support float32")
    skip_unless_shared_memory_fits(kernel, dtype)

    M = N = K = 256
    a = torch.randn((M, K), device="cuda", dtype=torch.float16).to(dtype)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16).to(dtype)
    c = torch.randn((M, N), device="cuda", dtype=dtype)
    expected = (0.5 * c.float()).to(dtype)

    if kernel == "naive":
        out = flashinfer.triton.sm_constraint_gemm.gemm(a, b, c=c, alpha=0.0, beta=0.5)
    elif kernel == "persistent":
        out = flashinfer.triton.sm_constraint_gemm.gemm_persistent(
            a, b, c=c, alpha=0.0, beta=0.5
        )
    else:
        out = flashinfer.triton.sm_constraint_gemm.gemm_descriptor_persistent(
            a, b.T.contiguous(), c=c, alpha=0.0, beta=0.5
        )

    assert torch.equal(out, expected)


@pytest.mark.parametrize("kernel", ["naive", "persistent", "descriptor_persistent"])
def test_sm_constraint_gemm_beta_nonzero_requires_c(kernel):
    # beta != 0 without c has no defined meaning: the wrapper would otherwise
    # fold its own uninitialized allocation into the result. The check must be
    # a real error, not an assert that python -O strips.
    a = torch.randn((256, 256), device="cuda", dtype=torch.float16)
    b = torch.randn((256, 256), device="cuda", dtype=torch.float16)
    fn = {
        "naive": flashinfer.triton.sm_constraint_gemm.gemm,
        "persistent": flashinfer.triton.sm_constraint_gemm.gemm_persistent,
        "descriptor_persistent": (
            flashinfer.triton.sm_constraint_gemm.gemm_descriptor_persistent
        ),
    }[kernel]
    with pytest.raises(ValueError, match="c must be provided when beta != 0"):
        fn(a, b, beta=0.5)


def print_all_on_failure(
    a, b, c_unmodified, c_torch, c_naive, c_persistent, c_descriptor
):
    print(f"a: {a}")
    print(f"b: {b}")
    print(f"c_unmodified: {c_unmodified}")
    if c_torch is not None:
        print(f"c_torch: {c_torch}")
    print(f"c_naive: {c_naive}")
    print(f"c_persistent: {c_persistent}")
    if c_descriptor is not None:
        print(f"c_descriptor: {c_descriptor}")


def print_max_diff_on_failure(target1, target2, out_dtype):
    max_diff = torch.max(torch.abs(target1.to(out_dtype) - target2.to(out_dtype)))
    print(f"max diff: {max_diff}")
    max_diff_index = torch.argmax(
        torch.abs(target1.to(out_dtype) - target2.to(out_dtype))
    )
    print(f"max diff index: {max_diff_index}")
    if target1.dim() > 1:
        max_diff_index = torch.unravel_index(max_diff_index, target1.shape)
    print(f"target1[max_diff_index]: {target1[max_diff_index]}")
    print(f"target2[max_diff_index]: {target2[max_diff_index]}")


@pytest.mark.parametrize(
    "M,N,K,dtype,out_dtype",
    [
        (64, 64, 0, torch.bfloat16, None),
        (64, 0, 64, torch.bfloat16, None),
        (64, 64, 12, torch.bfloat16, None),
        (64, 12, 64, torch.bfloat16, None),
        (64, 64, 20, torch.float16, None),
        (64, 64, 24, torch.float8_e4m3fn, None),
        (64, 20, 64, torch.float8_e4m3fn, torch.bfloat16),
        (64, 24, 64, torch.float8_e4m3fn, torch.float8_e4m3fn),
    ],
)
def test_gemm_descriptor_persistent_rejects_unaligned_tma_strides(
    M, N, K, dtype, out_dtype
):
    a = torch.randn((M, K), device="cuda", dtype=torch.float16).to(dtype)
    b = torch.randn((N, K), device="cuda", dtype=torch.float16).to(dtype)
    with pytest.raises(AssertionError, match="multiple of 16 bytes"):
        flashinfer.triton.sm_constraint_gemm.gemm_descriptor_persistent(
            a, b, out_dtype=out_dtype
        )


@pytest.mark.parametrize("N", [8, 24])
def test_gemm_descriptor_persistent_fp8_bf16_out_aligned_and_c_dtype_check(N):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 9:
        pytest.skip("These tests are only guaranteed to work on Hopper GPUs.")

    # FP8 inputs with BF16 output: N=8 (16B exact boundary) and N=24 (48B) are 16B aligned.
    # Pass an explicit zeroed output buffer to avoid pre-existing `beta == 0` epilogue
    # reads of uninitialized `torch.empty` memory (tracked in #4724 / #4725).
    a = torch.randn((64, 64), device="cuda", dtype=torch.float16).to(
        torch.float8_e4m3fn
    )
    b = torch.randn((N, 64), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
    c = torch.zeros((64, N), device="cuda", dtype=torch.bfloat16)
    out = flashinfer.triton.sm_constraint_gemm.gemm_descriptor_persistent(
        a, b, c=c, out_dtype=torch.bfloat16
    )
    ref = torch.matmul(a.float(), b.float().T).to(torch.bfloat16)
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out, ref, atol=1.0, rtol=1e-1)

    c_wrong = torch.empty((64, N), device="cuda", dtype=torch.float16)
    with pytest.raises(
        AssertionError, match="Incompatible dtypes between c and out_dtype"
    ):
        flashinfer.triton.sm_constraint_gemm.gemm_descriptor_persistent(
            a, b, c=c_wrong, out_dtype=torch.bfloat16
        )
