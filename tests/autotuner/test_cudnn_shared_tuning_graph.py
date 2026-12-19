"""cuDNN GEMM runners tune on shared all-plans graphs and serve per bucket.

Tuning enumerates and times (engine, knobs) tactics on one policy=ALL
override-shape graph per problem and M tier instead of one per M bucket; a
later call builds only the tuned tactic at its bucket's cache_m. The fp8 runner is covered in
test_autotuner_bmm_fp8.py.
"""

import pytest
import torch
import torch.nn.functional as F

from flashinfer import SfLayout, autotune, bmm_mxfp8, mm_bf16, mm_fp4, mm_mxfp8
from flashinfer.autotuner import AutoTuner
from flashinfer import nvfp4_quantize
from flashinfer.fp8_quantization import mxfp8_quantize
from flashinfer.gemm import gemm_base
from flashinfer.utils import get_compute_capability

N, K = 256, 512


def _bf16(m):
    a = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    return mm_bf16(a, w.T, backend="cudnn"), a @ w.T


def _fp4(m):
    a = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    sa = (448 * 6) / a.float().abs().max()
    sw = (448 * 6) / w.float().abs().max()
    a4, a_s = nvfp4_quantize(a, sa, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    w4, w_s = nvfp4_quantize(w, sw, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    out = mm_fp4(
        a4, w4.T, a_s, w_s.T, 1.0 / (sa * sw), torch.bfloat16,
        block_size=16, backend="cudnn", use_nvfp4=True,
    )  # fmt: skip
    return out, a @ w.T


def _mm_mxfp8(m):
    a = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    a8, a_s = mxfp8_quantize(a, sf_swizzle_layout=SfLayout.layout_128x4)
    w8, w_s = mxfp8_quantize(w, sf_swizzle_layout=SfLayout.layout_128x4)
    out = mm_mxfp8(a8, w8.T, a_s, w_s, out_dtype=torch.bfloat16, backend="cudnn")
    return out, a @ w.T


def _bmm_mxfp8(m):
    a = torch.randn(1, m, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1, N, K, device="cuda", dtype=torch.bfloat16)
    a8, a_s = mxfp8_quantize(a, is_sf_swizzled_layout=True)
    w8, w_s = mxfp8_quantize(w, is_sf_swizzled_layout=True)
    out = bmm_mxfp8(
        a8, w8.transpose(-2, -1), a_s, w_s, torch.bfloat16, backend="cudnn"
    )  # fmt: skip
    return out, torch.bmm(a, w.transpose(-2, -1))


CASES = {
    "mm_bf16": ("build_cudnn_gemm_bf16_graph_override_shape", _bf16, mm_bf16),
    "mm_fp4": ("build_cudnn_gemm_fp4_graph_override_shape", _fp4, mm_fp4),
    "mm_mxfp8": ("build_cudnn_gemm_mxfp8_graph_override_shape", _mm_mxfp8, mm_mxfp8),
    "bmm_mxfp8": ("build_cudnn_gemm_mxfp8_graph_override_shape", _bmm_mxfp8, bmm_mxfp8),
}


@pytest.mark.parametrize("op", list(CASES))
def test_cudnn_tuning_shares_one_all_plans_graph(op, monkeypatch):
    builder_name, call, api = CASES[op]
    cc = get_compute_capability(torch.device("cuda"))
    cc = cc[0] * 10 + cc[1]
    if not api.is_backend_supported("cudnn", cc):
        pytest.skip(f"{op} cudnn backend not supported on sm{cc}.")
    if op == "bmm_mxfp8" and cc // 10 != 10:
        pytest.skip("bmm_mxfp8 cudnn backend requires SM10x.")
    if not gemm_base._is_cudnn_override_shape_available():
        pytest.skip("cuDNN override_shape unavailable.")

    builds = []
    real_build = getattr(gemm_base, builder_name)

    def spy(*args, **kwargs):
        builds.append((kwargs["cache_m"], kwargs.get("tactic", -1)))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(gemm_base, builder_name, spy)
    gemm_base.clear_cudnn_graph_cache()
    torch.manual_seed(0)

    def run(m):
        out, ref = call(m)
        cos = F.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        )
        assert cos > 0.97

    with autotune(tune_mode=True):
        run(256)  # tunes every bucket up to 256
    all_plans = {cache_m for cache_m, tactic in builds if tactic == 0}
    assert all_plans == {
        *gemm_base._CUDNN_SHARED_CACHE_M_TIERS,
        gemm_base._OVERRIDE_SHAPE_CACHE_M,
    }

    builds.clear()
    run(100)  # bucket 128: built for the tuned tactic only
    assert all(cache_m == 128 and tactic != 0 for cache_m, tactic in builds)
    AutoTuner.get().clear_cache()
