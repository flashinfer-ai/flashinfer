import runpy

import pytest

from flashinfer.jit.attention.fmha_v2 import generator_utils


@pytest.mark.cpu_only
@pytest.mark.parametrize("trtllm", [False, True])
def test_fmha_v2_generated_namespace(monkeypatch, trtllm):
    monkeypatch.setenv("GENERATE_CU_TRTLLM", str(trtllm))
    monkeypatch.setenv("GENERATE_CUBIN", "1")
    # The generator reads its environment at import time.
    gen = runpy.run_path(generator_utils.__file__)
    specs = []
    gen["enumerate_hmma_flash_kernels"](specs, sm=100, dtype="fp16")
    spec = next(s for s in specs if s.head_size == 64)
    filename, launcher, kernel = gen["encode_name"](spec)
    source = gen["get_kernel_code"](spec, kernel, launcher)
    header = gen["get_cubin_header"]([], [(spec, filename, launcher, kernel)])

    config = "#include <flashinfer/trtllm/common/config.h>"
    common = '#include "../fused_multihead_attention_common.h"'
    for code in (source, header):
        assert (config in code) == trtllm
        assert ("TRTLLM_NAMESPACE_BEGIN" in code) == trtllm
        assert ("TRTLLM_NAMESPACE_END" in code) == trtllm
    if trtllm:
        assert source.index(config) < source.index(common)
