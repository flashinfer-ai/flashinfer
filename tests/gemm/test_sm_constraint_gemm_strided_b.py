import pytest
import torch

from flashinfer.triton.kernels import sm_constraint_gemm


@pytest.mark.parametrize("kernel_name", ["gemm_kernel", "gemm_kernel_persistent"])
@pytest.mark.parametrize("stride", [256, 1 << 24])
def test_gemm_strided_b(kernel_name, stride):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires SM80 or newer")
    if stride == 1 << 24 and torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("Need space for a 4 GiB strided allocation")

    # Only B has a large stride. Its last row starts at element 2**31 in
    # the large case. Transposing the same storage exercises stride_bn too.
    a = torch.ones((129, 129), dtype=torch.float16, device="cuda")
    storage = torch.empty_strided(
        (129, 129), (stride, 1), dtype=a.dtype, device=a.device
    )
    storage.fill_(1)
    storage[-1].fill_(5)
    a[-1].fill_(2)

    persistent = kernel_name == "gemm_kernel_persistent"
    grid = (1,) if persistent else (4,)
    kwargs = {"NUM_SMS": 1} if persistent else {}
    for b in (storage, storage.T):
        c = torch.full_like(a, 2)
        expected = torch.addmm(c.float(), a.float(), b.float())
        getattr(sm_constraint_gemm, kernel_name)[grid](
            a,
            b,
            c,
            129,
            129,
            129,
            *a.stride(),
            *b.stride(),
            *c.stride(),
            1.0,
            1.0,
            **kwargs,
        )
        torch.testing.assert_close(c.float(), expected, atol=0, rtol=0)
