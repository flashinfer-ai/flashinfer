import torch
import pytest
import torch.nn.functional as F
from flashinfer.utils import get_compute_capability


def _skip_if_not_sm90():
    cc = get_compute_capability(torch.device("cuda"))
    if cc[0] < 9:
        pytest.skip("tinygemm2 requires SM90+")


# Positive tests — parameterized correctness checks
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
@pytest.mark.parametrize("output_features", [32, 64, 128])
@pytest.mark.parametrize("input_features", [360, 720, 1440, 2880])
def test_tinygemm_bf16(batch_size, output_features, input_features):
    _skip_if_not_sm90()
    from flashinfer.gemm import tinygemm_bf16

    input = torch.randn(batch_size, input_features, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(
        output_features, input_features, device="cuda", dtype=torch.bfloat16
    )
    bias = torch.randn(output_features, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(batch_size, output_features, device="cuda", dtype=torch.bfloat16)

    tinygemm_bf16(input, weight, out, bias=bias)

    # Reference in FP32 for accuracy
    ref = F.linear(input.float(), weight.float(), bias.float()).bfloat16()

    cos_sim = F.cosine_similarity(
        ref.reshape(-1).float(), out.reshape(-1).float(), dim=0
    )
    assert cos_sim > 0.99, f"Cosine similarity {cos_sim:.6f} < 0.99"


# No-bias test — validates bias=None zero-fill path
@pytest.mark.parametrize("batch_size", [1, 4])
def test_tinygemm_bf16_no_bias(batch_size):
    _skip_if_not_sm90()
    from flashinfer.gemm import tinygemm_bf16

    input_features = 256
    output_features = 128

    input = torch.randn(batch_size, input_features, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(
        output_features, input_features, device="cuda", dtype=torch.bfloat16
    )
    out = torch.empty(batch_size, output_features, device="cuda", dtype=torch.bfloat16)

    tinygemm_bf16(input, weight, out)

    ref = (input.float() @ weight.float().T).bfloat16()

    cos_sim = F.cosine_similarity(
        ref.reshape(-1).float(), out.reshape(-1).float(), dim=0
    )
    assert cos_sim > 0.99, f"Cosine similarity {cos_sim:.6f} < 0.99"


# PDL tests — back-to-back launches with programmatic dependent launch
@pytest.mark.parametrize("num_launches", [2, 4, 8])
@pytest.mark.parametrize("batch_size", [1, 8, 16])
def test_tinygemm_bf16_pdl_back_to_back(num_launches, batch_size):
    """Test use_pdl=True with back-to-back launches on a clean stream.

    PDL (Programmatic Dependent Launch) enables overlapping DMA of kernel N
    with compute of kernel N-1. The first kernel's cudaGridDependencySynchronize()
    sees no previous PDL grid and returns immediately. Each subsequent kernel
    waits for the previous one's cudaTriggerProgrammaticLaunchCompletion() signal.

    We sync the device before launching to ensure no non-PDL ops are pending
    on the stream, then fire all PDL kernels back-to-back without host sync
    in between.
    """
    _skip_if_not_sm90()
    from flashinfer.gemm import tinygemm_bf16

    input_features = 2880
    output_features = 128

    # Pre-allocate everything before the PDL launch burst
    inputs = [
        torch.randn(batch_size, input_features, device="cuda", dtype=torch.bfloat16)
        for _ in range(num_launches)
    ]
    weight = torch.randn(
        output_features, input_features, device="cuda", dtype=torch.bfloat16
    )
    bias = torch.randn(output_features, device="cuda", dtype=torch.bfloat16)
    outs = [
        torch.empty(batch_size, output_features, device="cuda", dtype=torch.bfloat16)
        for _ in range(num_launches)
    ]

    # Ensure no pending non-PDL work on the stream
    torch.cuda.synchronize()

    # Fire all PDL kernels back-to-back (no host sync between them)
    for i in range(num_launches):
        tinygemm_bf16(inputs[i], weight, outs[i], bias=bias, use_pdl=True)

    # Sync and check correctness for every launch
    torch.cuda.synchronize()

    for i in range(num_launches):
        ref = F.linear(inputs[i].float(), weight.float(), bias.float()).bfloat16()
        cos_sim = F.cosine_similarity(
            ref.reshape(-1).float(), outs[i].reshape(-1).float(), dim=0
        )
        assert cos_sim > 0.99, (
            f"Launch {i}/{num_launches}: cosine similarity {cos_sim:.6f} < 0.99"
        )


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_tinygemm2_output_past_int32_index(has_bias, use_pdl):
    """batch_size * output_features > 2^31: the last rows lie past the int32
    index range and must still be stored in place (an lm_head autotuned at
    16k tokens hit an illegal memory access here)."""
    _skip_if_not_sm90()
    from flashinfer.gemm.routergemm import get_tinygemm2_module

    batch_size, output_features, input_features = 2**14 + 8, 2**17, 128
    if torch.cuda.mem_get_info()[0] < 3 * batch_size * output_features:
        pytest.skip("needs a 4.3 GB output")
    input = torch.randn(batch_size, input_features, device="cuda").bfloat16() / 8
    weight = torch.randn(output_features, input_features, device="cuda").bfloat16() / 8
    bias = torch.randn(output_features, device="cuda").bfloat16() if has_bias else None
    out = torch.full(
        (batch_size, output_features), float("nan"), device="cuda", dtype=torch.bfloat16
    )

    module = get_tinygemm2_module()
    if has_bias:
        module.tinygemm2_op(input, weight, bias, out, use_pdl)
    else:
        module.tinygemm2_nobias_op(input, weight, out, use_pdl)
    torch.cuda.synchronize()

    rows = [0, 1] + list(range(batch_size - 8, batch_size))
    ref = F.linear(
        input[rows].float(), weight.float(), bias.float() if has_bias else None
    )
    torch.testing.assert_close(out[rows].float(), ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("operand", ["input", "weight"])
def test_tinygemm_bf16_rejects_misaligned_tma_operand(monkeypatch, operand):
    """Contiguous BF16 slices with non-16B-aligned base pointers must raise
    ValueError before TMA descriptor encoding (#11004)."""
    from flashinfer.gemm import routergemm

    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _dev: (9, 0))
    M, N, K = 4, 64, 256
    raw_a = torch.empty(M * K + 1, device="cuda", dtype=torch.bfloat16)
    raw_w = torch.empty(N * K + 1, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

    a = raw_a[1:].view(M, K) if operand == "input" else raw_a[:-1].view(M, K)
    w = raw_w[1:].view(N, K) if operand == "weight" else raw_w[:-1].view(N, K)
    assert a.is_contiguous() and w.is_contiguous()

    with pytest.raises(ValueError, match=f"{operand} must be 16-byte aligned"):
        routergemm.tinygemm_bf16(a, w, out)


@pytest.mark.parametrize("input_features", [1, 12, 68])
def test_tinygemm_bf16_rejects_unaligned_input_features(monkeypatch, input_features):
    """input_features not divisible by 8 violates the 16-byte TMA row stride
    and must raise ValueError (#11004)."""
    from flashinfer.gemm import routergemm

    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _dev: (9, 0))
    a = torch.empty((4, input_features), device="cuda", dtype=torch.bfloat16)
    w = torch.empty((64, input_features), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((4, 64), device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="input_features .* must be a multiple of 8"):
        routergemm.tinygemm_bf16(a, w, out)


@pytest.mark.parametrize("input_features", [8, 64, 256, 360, 720, 1440, 2880])
def test_tinygemm_bf16_accepts_aligned_slices_and_k(monkeypatch, input_features):
    """16-byte-aligned contiguous views (including non-zero storage offsets and
    non-32B-aligned out) with K % 8 == 0 pass validation."""
    from flashinfer.gemm import routergemm

    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _dev: (9, 0))
    M, N = 4, 64
    raw_a = torch.empty(M * input_features + 8, device="cuda", dtype=torch.bfloat16)
    raw_w = torch.empty(N * input_features + 8, device="cuda", dtype=torch.bfloat16)
    raw_out = torch.empty(M * N + 8, device="cuda", dtype=torch.bfloat16)

    a = raw_a[8:].view(M, input_features)
    w = raw_w[8:].view(N, input_features)
    out = raw_out[8:].view(M, N)
    assert a.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0
    assert routergemm._tinygemm_bf16_shape_checks(a, w, out, None, False) is True


def test_tinygemm_bf16_sm100_small_k_bias_falls_back_to_reference(monkeypatch):
    """SM100 tinygemm2_sm100 requires K >= 64; smaller K multiples of 8 fall back."""
    import flashinfer.gemm.routergemm as rg

    calls = []

    class _FakeMod:
        def __init__(self, tag):
            self.tag = tag

        def tinygemm2_op(self, *args):
            calls.append((self.tag, "ref"))

        def tinygemm2_sm100_op(self, *args):
            calls.append((self.tag, "sm100"))

    monkeypatch.setattr(rg, "_tinygemm2_wgmma_program", lambda *a, **k: None)
    monkeypatch.setattr(rg, "_tinygemm2_tcgen05_program", lambda *a, **k: None)
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(rg, "_use_tinygemm2_sm100", lambda dev: True)
    monkeypatch.setattr(rg, "get_tinygemm2_module", lambda: _FakeMod("ref"))
    monkeypatch.setattr(rg, "get_tinygemm2_sm100_module", lambda: _FakeMod("sm100"))

    for k, expected in [(8, ("ref", "ref")), (64, ("sm100", "sm100"))]:
        calls.clear()
        inp = torch.empty((1, k), dtype=torch.bfloat16, device="cuda")
        wt = torch.empty((16, k), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((1, 16), dtype=torch.bfloat16, device="cuda")
        bias = torch.empty((16,), dtype=torch.bfloat16, device="cuda")
        rg.tinygemm_bf16(inp, wt, out, bias)
        assert calls == [expected]
