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

import pytest
import torch

from flashinfer import mm_fp4, mm_mxfp8
from flashinfer.gemm import gemm_base
from flashinfer.gemm.gemm_mm_mxfp8_cute_dsl import _b12x_mxfp8_dsl_supported
from flashinfer.jit.cpp_ext import is_cuda_version_at_least
from flashinfer.utils import BackendSupportedError, is_sm12x_supported


def _offset(tensor, nbytes):
    offset = nbytes // tensor.element_size()
    storage = tensor.new_zeros(tensor.numel() + offset)
    assert storage.data_ptr() % 32 == 0
    return storage.as_strided(tensor.shape, tensor.stride(), offset).copy_(tensor)


def _cudnn_fp4_available():
    try:
        gemm_base._check_cudnn_fp4_availability()  # pyright: ignore[reportPrivateUsage]
    except RuntimeError:
        return False
    return True


@pytest.fixture(params=["nvfp4", "mxfp4", "mxfp8"])
def gemm(request):
    fmt = request.param
    if not is_sm12x_supported(torch.device("cuda")) or not is_cuda_version_at_least(
        "12.9" if fmt == "nvfp4" else "13.0"
    ):
        pytest.skip("requires b12x")
    if fmt == "mxfp8" and not _b12x_mxfp8_dsl_supported():
        pytest.skip("requires nvidia-cutlass-dsl >= 4.6.0")

    # E4M3 0x38 and E8M0 127 both encode 1.0. With unit inputs and scales,
    # swizzling is immaterial and every dot product is exactly 128.
    out = torch.empty(128, 128, device="cuda", dtype=torch.bfloat16)
    if fmt == "mxfp8":
        a = torch.ones_like(out).to(torch.float8_e4m3fn)
        sf = a.new_full((512,), 127, dtype=torch.uint8)
        return mm_mxfp8, dict(a=a, b=a.T, a_descale=sf, b_descale=sf, out=out)
    nv = fmt == "nvfp4"
    a = out.new_full((128, 64), 0x22, dtype=torch.uint8)  # two E2M1 ones
    sf = a.new_full((128, 8 if nv else 4), 0x38 if nv else 127)
    args = dict(a=a, b=a.T, a_descale=sf, b_descale=sf.T, out=out)
    args.update(use_nvfp4=nv, block_size=16 if nv else 32)
    return mm_fp4, args


def test_b12x_empty_input(gemm):
    op, args = gemm
    for name in ("a", "a_descale", "out"):
        args[name] = args[name][:0]
    with pytest.raises(ValueError, match="nonempty a"):
        op(**args, backend="b12x")


def test_b12x_offset_views(gemm):
    op, args = gemm
    shifted = args.copy()
    for name in ("a", "b", "a_descale", "b_descale", "out"):
        align = 32 if name in ("a", "b") else 16
        shifted[name] = _offset(args[name], align)
        with pytest.raises(ValueError, match=rf"{align}-byte aligned {name}\b"):
            op(**(args | {name: _offset(args[name], align // 2)}), backend="b12x")
        misaligned = args | {name: _offset(args[name], 8)}
        # NVFP4 auto may still select CUTLASS for an unaligned view.
        if args.get("use_nvfp4"):
            if _cudnn_fp4_available():
                with pytest.raises(ValueError, match=rf"16-byte aligned {name}\b"):
                    op(**misaligned, backend="cudnn")
        else:
            with pytest.raises(BackendSupportedError):
                op(**misaligned, backend="auto")
    op(**shifted, backend="b12x")
    assert (shifted["out"] == 128).all()


def test_auto_alignment_fallback(gemm):
    op, args = gemm
    args.pop("out")
    args["a"] = _offset(args["a"], 16)
    args["b"] = _offset(args["b"], 16)
    if args.get("use_nvfp4"):
        args["alpha"] = torch.ones(1, device="cuda")
    if op is mm_mxfp8 and gemm_base.CUDNN_AVAILABLE:
        assert (op(**args, backend="cudnn") == 128).all()
    if args.get("use_nvfp4") is False:
        if not gemm_base.CUDNN_AVAILABLE or gemm_base.cudnn.backend_version() < 91400:
            pytest.skip("MXFP4 fallback requires cuDNN 9.14+")
        with pytest.raises(BackendSupportedError):
            op(**(args | {"a_descale": args["a_descale"].flatten()}), backend="auto")
    assert (op(**args, backend="auto") == 128).all()
