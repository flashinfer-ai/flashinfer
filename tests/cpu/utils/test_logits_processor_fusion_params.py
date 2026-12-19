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

from flashinfer.logits_processor import (
    LogitsPipe,
    MinP,
    Sample,
    Softmax,
    Temperature,
    TensorType,
    TopK,
    TopP,
)


def test_logits_pipe_fusion_preserves_default_params_and_deterministic():
    """Fused ops built by LogitsPipe(compile=True) must preserve constituent default_params."""
    p_temp_softmax = LogitsPipe(
        [Temperature(temperature=0.8), Softmax(enable_pdl=False)], compile=True
    )
    assert p_temp_softmax.compiled_ops[0].default_params["temperature"] == 0.8
    assert p_temp_softmax.compiled_ops[0].default_params["enable_pdl"] is False

    p_topk_topp = LogitsPipe(
        [
            TopK(joint_topk_topp=True, top_k=5),
            TopP(top_p=0.9),
            Sample(deterministic=False),
        ],
        input_type=TensorType.PROBS,
        compile=True,
    )
    assert p_topk_topp.compiled_ops[0].default_params["deterministic"] is False
    assert p_topk_topp.compiled_ops[0].default_params["top_k"] == 5
    assert p_topk_topp.compiled_ops[0].default_params["top_p"] == 0.9
    assert "joint_topk_topp" not in p_topk_topp.compiled_ops[0].default_params

    p_topk = LogitsPipe(
        [TopK(top_k=4), Sample(deterministic=False)],
        input_type=TensorType.PROBS,
        compile=True,
    )
    assert p_topk.compiled_ops[0].default_params["top_k"] == 4
    assert p_topk.compiled_ops[0].default_params["deterministic"] is False
    assert "joint_topk_topp" not in p_topk.compiled_ops[0].default_params

    p_topp = LogitsPipe(
        [TopP(top_p=0.85), Sample(deterministic=False)],
        input_type=TensorType.PROBS,
        compile=True,
    )
    assert p_topp.compiled_ops[0].default_params["top_p"] == 0.85
    assert p_topp.compiled_ops[0].default_params["deterministic"] is False

    p_minp = LogitsPipe(
        [MinP(min_p=0.05), Sample(deterministic=False)],
        input_type=TensorType.PROBS,
        compile=True,
    )
    assert p_minp.compiled_ops[0].default_params["min_p"] == 0.05
    assert p_minp.compiled_ops[0].default_params["deterministic"] is False
