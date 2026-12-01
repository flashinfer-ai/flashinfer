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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, 1),
        ({"has_sm90": False}, 0),
        ({"f16_dtype_": [torch.float16]}, 0),
        ({"f8_dtype_": [torch.float8_e5m2]}, 0),
        ({"fa3_head_dim_": [(64, 64)]}, 0),
        ({"use_sliding_window_": [True]}, 0),
        ({"use_logits_soft_cap_": [True]}, 0),
        ({"fa3_head_dim_": [(128, 128), (256, 256), (128, 128)]}, 1),
    ],
)
def test_aot_includes_default_fp8_context_backend(monkeypatch, overrides, expected):
    from flashinfer import aot

    # Isolate registration from unrelated attention source generation and CUDA.
    monkeypatch.setattr(aot, "gen_fa3", lambda **kwargs: ())
    monkeypatch.setattr(
        aot, "gen_batch_mla_module", lambda **kwargs: SimpleNamespace(name="mla")
    )
    backend = Mock(return_value=SimpleNamespace(name="gqa_context_fp8_paged_sm90"))
    monkeypatch.setattr(aot, "gen_gqa_context_fp8_paged_sm90_module", backend)
    options = dict(
        f16_dtype_=[torch.float16, torch.bfloat16],
        f8_dtype_=[torch.float8_e4m3fn, torch.float8_e5m2],
        fa2_head_dim_=[],
        fa3_head_dim_=[(128, 128), (256, 256)],
        use_sliding_window_=[False, True],
        use_logits_soft_cap_=[False, True],
        has_sm90=True,
        has_sm100=False,
        has_sm103=False,
        has_sm110=False,
        add_gemma=False,
        add_oai_oss=False,
    )
    options.update(overrides)
    specs = list(aot.gen_attention(**options))
    assert backend.call_count == expected
    assert sum(spec.name == "gqa_context_fp8_paged_sm90" for spec in specs) == expected
