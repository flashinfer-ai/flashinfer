"""
This is the test file for MaskedBatchedMatmulCuteDSL kernel.
`test_blockscaled_gemm_python_interface` is the python interface test. For pytorch DLFW, refer to this.
"""

from typing import Tuple

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
import pytest
import torch
from cutlass.cute.runtime import from_dlpack

from flashinfer.gemm import (
    Sm100BlockScaledPersistentDenseGemmKernel,  # not used in python interface
    grouped_gemm_nt_masked,  # deepgemm-like python interface for DLFW integration
    create_scale_factor_tensor,
)
from flashinfer.cute_dsl.utils import (
    get_cutlass_dtype,
    get_num_sm,
    is_cute_dsl_arch_supported,
    is_cute_dsl_available,
)
from flashinfer.utils import is_sm100a_supported, is_sm100f_supported


@pytest.mark.skipif(
    not is_cute_dsl_available(), reason="Please `pip install nvidia-cutlass-dsl`"
)
@pytest.mark.skipif(
    torch.cuda.is_available()
    and not is_cute_dsl_arch_supported(
        *torch.cuda.get_device_capability(0), native_only=True
    ),
    reason="installed CuTe DSL does not support this GPU architecture",
)
@pytest.mark.parametrize("lm", [(1, 1024), (2, 512), (4, 256)])
@pytest.mark.parametrize("kn", [(7168, 4096), (2048, 7168)])
@pytest.mark.parametrize(
    "ab_dtype,sf_dtype,c_dtype,sf_vec_size",
    [
        ("float4_e2m1fn", "float8_e8m0fnu", "float16", 16),
        ("float4_e2m1fn", "float8_e8m0fnu", "bfloat16", 16),
        ("float4_e2m1fn", "float8_e8m0fnu", "float32", 16),
        ("float4_e2m1fn", "float8_e4m3fn", "float16", 16),
        ("float4_e2m1fn", "float8_e4m3fn", "bfloat16", 16),
        ("float4_e2m1fn", "float8_e4m3fn", "float32", 16),
        ("float8_e4m3fn", "float8_e8m0fnu", "bfloat16", 32),
        ("float8_e4m3fn", "float8_e8m0fnu", "float16", 32),
        ("float8_e4m3fn", "float8_e8m0fnu", "float32", 32),
        ("float8_e4m3fn", "float8_e8m0fnu", "float8_e4m3fn", 32),
        ("float8_e4m3fn", "float8_e8m0fnu", "float8_e5m2", 32),
        ("float8_e5m2", "float8_e8m0fnu", "bfloat16", 32),
        ("float8_e5m2", "float8_e8m0fnu", "float16", 32),
        ("float8_e5m2", "float8_e8m0fnu", "float32", 32),
        ("float8_e5m2", "float8_e8m0fnu", "float8_e4m3fn", 32),
        ("float8_e5m2", "float8_e8m0fnu", "float8_e5m2", 32),
    ],
)
@pytest.mark.parametrize("a_major", ["k"])
@pytest.mark.parametrize("b_major", ["k"])
@pytest.mark.parametrize("c_major", ["n"])
@pytest.mark.parametrize("fuse_alpha", [False, True])
@pytest.mark.parametrize("alpha_dtype", ["float32"])
@pytest.mark.parametrize("mma_tiler_mn", [(128, 128)])
@pytest.mark.parametrize("cluster_shape_mn", [(1, 1)])
@pytest.mark.parametrize("tolerance", [1e-01])
@pytest.mark.parametrize("iterations", [3])
@pytest.mark.parametrize("enable_dst_signals", [False, True])
def test_blockscaled_gemm_python_interface(
    lm: Tuple[int, int],
    kn: Tuple[int, int],
    ab_dtype: cutlass.dtype,
    sf_dtype: cutlass.dtype,
    sf_vec_size: int,
    c_dtype: cutlass.dtype,
    a_major: str,
    b_major: str,
    c_major: str,
    fuse_alpha: bool,
    alpha_dtype: cutlass.dtype,
    mma_tiler_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    tolerance: float,
    iterations: int,
    enable_dst_signals: int,
):
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    device_ver = torch.cuda.get_device_capability(device)
    supported_device_vers = [(10, 0), (10, 3), (10, 7)]
    if device_ver not in supported_device_vers:
        pytest.skip(
            f"Cute-dsl backend is only supported on {supported_device_vers}, skipping {device_ver}."
        )

    l, m = lm
    k, n = kn
    if l == 1:
        pytest.xfail("nvidia-cutlass-dsl has issue when l=1")

    sm_count = get_num_sm(device) if enable_dst_signals else None

    print(f"device: {device}")

    if not Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
        get_cutlass_dtype(ab_dtype),
        get_cutlass_dtype(sf_dtype),
        sf_vec_size,
        get_cutlass_dtype(c_dtype),
        mma_tiler_mn,
        cluster_shape_mn,
        m,
        n,
        k,
        l,
        a_major,
        b_major,
        c_major,
    ):
        pytest.skip(
            f"Unsupported testcase {ab_dtype}, {sf_dtype}, {sf_vec_size}, {c_dtype},  {mma_tiler_mn}, {cluster_shape_mn}, {m}, {n}, {k}, {l}, {a_major}, {b_major}, {c_major}"
        )

    if not (a_major == "k" and b_major == "k" and c_major == "n"):
        # not supported since we try to align deepgemm for now
        pytest.skip(
            f"Skip non deepgemm-like cases {a_major}, {b_major}, {c_major}. Might be added later"
        )

    a_ref = cutlass_torch.matrix(
        l, m, k, a_major == "m", cutlass.Float32, device=device
    )
    b_ref = cutlass_torch.matrix(
        l, n, k, b_major == "n", cutlass.Float32, device=device
    )
    c_ref = cutlass_torch.matrix(
        l, m, n, c_major == "m", cutlass.Float32, device=device
    )

    a_tensor, a_torch = cutlass_torch.cute_tensor_like(
        a_ref,
        get_cutlass_dtype(ab_dtype),
        is_dynamic_layout=True,
        assumed_align=16,
    )
    b_tensor, b_torch = cutlass_torch.cute_tensor_like(
        b_ref,
        get_cutlass_dtype(ab_dtype),
        is_dynamic_layout=True,
        assumed_align=16,
    )
    c_tensor, c_torch = cutlass_torch.cute_tensor_like(
        c_ref,
        get_cutlass_dtype(c_dtype),
        is_dynamic_layout=True,
        assumed_align=16,
    )
    alpha_tensor = (
        torch.randn(l, dtype=torch.float32, device=device) if fuse_alpha else None
    )

    # for deepgemm-like python interface
    if ab_dtype == "float4_e2m1fn":
        m, k, l = a_torch.shape
        n, k, l = b_torch.shape
        # slice into half after flatten
        half_len_a = a_torch.numel() // 2
        half_len_b = b_torch.numel() // 2
        a_torch = (
            a_torch.permute(2, 0, 1)
            .flatten()[:half_len_a]
            .reshape(l, m, k // 2)
            .permute(1, 2, 0)
        )
        b_torch = (
            b_torch.permute(2, 0, 1)
            .flatten()[:half_len_b]
            .reshape(l, n, k // 2)
            .permute(1, 2, 0)
        )

    sfa_ref, sfa_tensor, sfa_torch = create_scale_factor_tensor(
        l, m, k, sf_vec_size, get_cutlass_dtype(sf_dtype), device
    )
    sfb_ref, sfb_tensor, sfb_torch = create_scale_factor_tensor(
        l, n, k, sf_vec_size, get_cutlass_dtype(sf_dtype), device
    )
    masked_m_tensor = torch.randint(0, m, (l,), dtype=torch.int32, device=device)

    for _ in range(iterations):
        dst_signals = (
            torch.zeros((l,), dtype=torch.uint32, device="cuda")
            if enable_dst_signals
            else None
        )

        # deepgemm-like python interface: fp4 packed, for DLFW integration
        grouped_gemm_nt_masked(
            (a_torch, sfa_torch),
            (b_torch, sfb_torch),
            c_torch,
            masked_m_tensor,
            ab_dtype=ab_dtype,
            sf_dtype=sf_dtype,
            c_dtype=c_dtype,
            sf_vec_size=sf_vec_size,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            alpha=alpha_tensor,
            alpha_dtype=alpha_dtype,
            sm_count=sm_count,
            dst_signals=dst_signals,
        )

        if enable_dst_signals:
            assert torch.all(dst_signals == sm_count), f"{dst_signals}"

    # compute ref output
    if not fuse_alpha:
        alpha_tensor = torch.ones(l, dtype=torch.float32, device=device)
    res_a = torch.einsum("mkl,mkl->mkl", a_ref, sfa_ref)
    res_b = torch.einsum("nkl,nkl->nkl", b_ref, sfb_ref)
    ref = torch.einsum("mkl,nkl->mnl", res_a, res_b)
    ref = torch.einsum("mnl,l->mnl", ref, alpha_tensor)

    # Convert c back to f32 for comparison.
    cute.testing.convert(
        c_tensor,
        from_dlpack(c_ref, assumed_align=16).mark_layout_dynamic(
            leading_dim=(1 if c_major == "n" else 0)
        ),
    )

    if c_dtype in ("float32", "float16", "bfloat16"):
        for i in range(l):
            # skip testing c_ref & ref
            torch.testing.assert_close(
                c_ref[: masked_m_tensor[i].item(), :, i],
                ref[: masked_m_tensor[i].item(), :, i],
                atol=tolerance,
                rtol=1e-02,
            )
    elif c_dtype in ("float8_e5m2", "float8_e4m3fn"):
        # Convert ref : f32 -> f8 -> f32
        ref_f8_ = torch.empty(*(l, m, n), dtype=torch.uint8, device=device).permute(
            1, 2, 0
        )
        ref_f8 = from_dlpack(ref_f8_, assumed_align=16).mark_layout_dynamic(
            leading_dim=1
        )
        ref_f8.element_type = get_cutlass_dtype(c_dtype)
        ref = ref.permute(2, 0, 1).contiguous().permute(1, 2, 0)
        ref_tensor = from_dlpack(ref, assumed_align=16).mark_layout_dynamic(
            leading_dim=1
        )
        cute.testing.convert(ref_tensor, ref_f8)
        cute.testing.convert(ref_f8, ref_tensor)
        for i in range(l):
            # skip testing c_ref & ref
            torch.testing.assert_close(
                c_ref[: masked_m_tensor[i].item(), :, i],
                ref[: masked_m_tensor[i].item(), :, i],
                atol=tolerance,
                rtol=1e-02,
            )


@pytest.mark.skipif(
    not is_cute_dsl_available(), reason="Please `pip install nvidia-cutlass-dsl`"
)
@pytest.mark.skipif(
    torch.cuda.is_available()
    and not is_cute_dsl_arch_supported(
        *torch.cuda.get_device_capability(0), native_only=True
    ),
    reason="installed CuTe DSL does not support this GPU architecture",
)
def test_grouped_gemm_nt_masked_scheduler_empty_experts():
    """Regression test for draining MaskedScheduler past empty experts."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda:0")
    if not (
        is_sm100a_supported(dev)
        or is_sm100f_supported(dev)
        or torch.cuda.get_device_capability(dev) in ((8, 0), (8, 6), (8, 7), (8, 9))
    ):
        pytest.skip("NVFP4 grouped GEMM requires SM100")

    sf_vec = 16
    m, n, k, num_experts = 128, 128, 256, 4
    k_packed, num_m_tiles, num_k_sf = k // 2, m // 128, k // sf_vec
    num_k_sf_tiles = num_k_sf // 4
    sf_shape = (32, 4, num_m_tiles, 4, num_k_sf_tiles, num_experts)

    a = torch.full((m, k_packed, num_experts), 0x11, dtype=torch.uint8, device=dev)
    b = torch.full((n, k_packed, num_experts), 0x11, dtype=torch.uint8, device=dev)
    sfa = torch.ones(sf_shape, dtype=torch.float8_e4m3fn, device=dev)
    sfb = torch.ones(sf_shape, dtype=torch.float8_e4m3fn, device=dev)
    sentinel = 13.0

    def run(masked_m_values):
        output = torch.full(
            (num_experts, m, n), sentinel, dtype=torch.bfloat16, device=dev
        ).permute(1, 2, 0)
        masked_m = torch.tensor(masked_m_values, dtype=torch.int32, device=dev)
        grouped_gemm_nt_masked(
            (a, sfa),
            (b, sfb),
            output,
            masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=sf_vec,
        )
        # Surface asynchronous illegal memory accesses in the test process.
        torch.cuda.synchronize()
        return output.permute(2, 0, 1).clone()

    full = run([m] * num_experts)
    trailing_empty = run([m, 0, 0, 0])
    torch.testing.assert_close(trailing_empty[0], full[0], atol=0.0, rtol=0.0)
    assert torch.all(trailing_empty[1:] == sentinel)

    all_empty = run([0] * num_experts)
    assert torch.all(all_empty == sentinel)


@pytest.mark.skipif(
    not is_cute_dsl_available(), reason="Please `pip install nvidia-cutlass-dsl`"
)
@pytest.mark.skipif(
    torch.cuda.is_available()
    and not is_cute_dsl_arch_supported(
        *torch.cuda.get_device_capability(0), native_only=True
    ),
    reason="installed CuTe DSL does not support this GPU architecture",
)
def test_grouped_gemm_nt_masked_output_layout_contract():
    """Regression test for issue #3103.

    grouped_gemm_nt_masked builds the C tensor with a canonical ordered layout
    derived from c_major (it ignores the output's actual strides) and stores it
    via TMA over (M, N) tiles. An output whose contiguous dim is the expert/batch
    (L) dim cannot be stored correctly and previously caused SILENT cross-expert
    output corruption. It must now be rejected, and a compliant (N-contiguous)
    output must not leak across experts.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda:0")
    # cute-dsl grouped GEMM is SM100-only (SM110 is explicitly unsupported).
    if not (
        is_sm100a_supported(dev)
        or is_sm100f_supported(dev)
        or torch.cuda.get_device_capability(dev) in ((8, 0), (8, 6), (8, 7), (8, 9))
    ):
        pytest.skip("NVFP4 grouped GEMM requires SM100")

    sf_vec = 16
    m, n, k, E = 128, 128, 256, 2
    k_packed, rm, k_sf = k // 2, m // 128, k // sf_vec
    rk = k_sf // 4
    sf_shape = (32, 4, rm, 4, rk, E)

    def run(out, scale_byte):
        aq = torch.full((m, k_packed, E), 0x11, dtype=torch.uint8, device=dev)
        w = torch.full((n, k_packed, E), 0x11, dtype=torch.uint8, device=dev)
        w_bs = torch.ones(E, n, k_sf, dtype=torch.float8_e4m3fn, device=dev)
        masked_m = torch.full((E,), m, dtype=torch.int32, device=dev)
        alpha = torch.ones(1, 1, E, dtype=torch.float32, device=dev)
        sf = torch.ones(sf_shape, dtype=torch.float8_e4m3fn, device=dev)
        raw = sf.view(torch.uint8)
        raw[0, 0, 0, 0, 0, 0] = scale_byte  # perturb expert 0 only
        sf = raw.view(torch.float8_e4m3fn).reshape(sf_shape)
        out.zero_()
        grouped_gemm_nt_masked(
            (aq, sf),
            (w, w_bs),
            out,
            masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=sf_vec,
            alpha=alpha,
            alpha_dtype="float32",
        )
        torch.cuda.synchronize()
        return out.permute(2, 0, 1).clone()  # [E, m, n]

    # Compliant output (N contiguous, expert dim outermost): no cross-expert leak.
    def canonical_out():
        return torch.zeros(E, m, n, dtype=torch.bfloat16, device=dev).permute(1, 2, 0)

    base = run(canonical_out(), 0x3C)  # all scales = 1.0
    perturbed = run(canonical_out(), 0x7F)  # expert 0 scale = NaN
    assert not torch.isnan(perturbed[1]).any(), "NaN leaked into expert 1"
    torch.testing.assert_close(base[1], perturbed[1], atol=0.0, rtol=0.0)

    # Non-compliant output (expert dim innermost) must be rejected, not silently
    # corrupt results across experts.
    with pytest.raises(ValueError, match="cross-expert|c_major|contiguous"):
        run(torch.zeros(m, n, E, dtype=torch.bfloat16, device=dev), 0x7F)


@pytest.mark.skipif(
    not is_cute_dsl_available(), reason="Please `pip install nvidia-cutlass-dsl`"
)
@pytest.mark.skipif(
    torch.cuda.is_available()
    and not is_cute_dsl_arch_supported(
        *torch.cuda.get_device_capability(0), native_only=True
    ),
    reason="installed CuTe DSL does not support this GPU architecture",
)
@pytest.mark.parametrize("cluster_shape_mn", [(2, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("is_swap_ab", [False, True])
def test_grouped_gemm_nt_masked_cluster_shapes(cluster_shape_mn, is_swap_ab):
    """End-to-end GPU test for grouped_gemm_nt_masked with cluster_shape_mn > (1, 1)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda:0")
    if not (is_sm100a_supported(dev) or is_sm100f_supported(dev)):
        pytest.skip("NVFP4 grouped GEMM requires SM100")
    if is_swap_ab and torch.cuda.get_device_capability(dev) == (10, 7):
        pytest.skip("The Rubin (SM107) masked grouped GEMM does not support is_swap_ab")

    sf_vec = 16
    m, n, k, num_experts = 384, 256, 256, 3
    k_packed = k // 2
    num_k_sf_tiles = (k // sf_vec) // 4
    sfa_shape = (32, 4, m // 128, 4, num_k_sf_tiles, num_experts)
    sfb_shape = (32, 4, n // 128, 4, num_k_sf_tiles, num_experts)

    torch.manual_seed(0)
    a = torch.randint(
        0, 256, (num_experts, m, k_packed), dtype=torch.uint8, device=dev
    ).permute(1, 2, 0)
    b = torch.randint(
        0, 256, (num_experts, n, k_packed), dtype=torch.uint8, device=dev
    ).permute(1, 2, 0)
    sfa = torch.ones(sfa_shape, dtype=torch.float8_e4m3fn, device=dev)
    sfb = torch.ones(sfb_shape, dtype=torch.float8_e4m3fn, device=dev)
    masked_m = torch.tensor([384, 128, 200], dtype=torch.int32, device=dev)

    def run(cluster):
        output = torch.zeros((num_experts, m, n), dtype=torch.bfloat16, device=dev)
        out = output.permute(2, 1, 0) if is_swap_ab else output.permute(1, 2, 0)
        grouped_gemm_nt_masked(
            (a, sfa),
            (b, sfb),
            out,
            masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=sf_vec,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=cluster,
            is_swap_ab=is_swap_ab,
        )
        torch.cuda.synchronize()
        return output

    ref = run((1, 1))
    actual = run(cluster_shape_mn)
    for i, rows in enumerate(masked_m.tolist()):
        torch.testing.assert_close(actual[i, :rows], ref[i, :rows], atol=0.0, rtol=0.0)


if __name__ == "__main__":
    test_blockscaled_gemm_python_interface(
        lm=(1, 1024),
        kn=(7168, 4096),
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e8m0fnu",
        sf_vec_size=16,
        c_dtype="float16",
        a_major="k",
        b_major="k",
        c_major="n",
        fuse_alpha=False,
        alpha_dtype="float32",
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(2, 1),
        tolerance=1e-01,
        iterations=3,
        sm_count=132,
        enable_dst_signals=True,
    )
