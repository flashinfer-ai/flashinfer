# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shape contracts for automatic selective policy selection."""

import torch

MODEL_CONFIGS = {
    "DS-V3.2": (64, 128, 2048, 1),
    "DS-V4-Flash": (64, 128, 512, 4),
    "DS-V4-Pro": (64, 128, 1024, 4),
    "GLM-5.3-Flash": (32, 128, 512, 4),
    "GLM-5.3": (32, 128, 2048, 1),
    "Qwen3.8-Flash-Next": (4, 128, 512, 4),
    "Kimi-K3.1-Pro": (32, 128, 2048, 1),
    "DS-V4.1-Flash": (32, 128, 512, 2),
}


def resolve_model_config(heads, head_dim, top_k, compression_ratio, model_config=None):
    """Infer a policy; an optional name asserts the same configuration.

    Unrecognized configurations retain the general numerical contract. In
    particular, H4 inputs do not imply Qwen's constant weights.
    Qwen's numerical constraints apply only to an explicitly named model.
    Kimi shares GLM-5.3's shape and policy.
    H32/D128/K512 infers DS-V4.1-Flash at ratio 2. At ratio 1, callers
    must name DS-V4.1-Flash explicitly to select its candidate-layer policy.
    """
    config = (heads, head_dim, top_k, compression_ratio)
    if model_config == "DS-V4.1-Flash" and config in (
        (32, 128, 512, 1),
        (32, 128, 512, 2),
    ):
        return model_config
    inferred = next(
        (name for name, value in MODEL_CONFIGS.items() if value == config), None
    )
    if model_config is not None and (
        not isinstance(model_config, str)
        or model_config not in MODEL_CONFIGS
        or MODEL_CONFIGS[model_config] != config
    ):
        raise ValueError(
            "cutedsl model_config must match num_heads, head_dim, top_k and compression_ratio"
        )
    if inferred == "Qwen3.8-Flash-Next" and model_config is None:
        return None
    return model_config if model_config is not None else inferred


def resolve_uniform_query_weight(
    uniform_query_weight: bool | None,
    *,
    backend: str,
    model_config: str | None,
) -> bool:
    """Resolve ``uniform_query_weight`` for a selective backend and model config.

    On ``backend="primsts"``, ``model_config="Qwen3.8-Flash-Next"`` turns on
    uniform weights automatically when ``uniform_query_weight`` is omitted
    (``None``) and rejects an explicit ``False``. Other model configs and
    ``model_config=None`` keep uniform weights opt-in.
    """
    if uniform_query_weight is not None and type(uniform_query_weight) is not bool:
        raise TypeError("uniform_query_weight must be bool or None")
    if backend == "primsts" and model_config == "Qwen3.8-Flash-Next":
        if uniform_query_weight is False:
            raise ValueError(
                f"model_config={model_config!r} with backend='primsts' requires "
                "uniform_query_weight=True; omit uniform_query_weight or pass True"
            )
        return True
    if uniform_query_weight is True and backend != "primsts":
        raise ValueError("uniform_query_weight requires backend='primsts'")
    return bool(uniform_query_weight)


def validate_uniform_query_weight(weight, *, uniform_query_weight: bool, math_mode):
    """Validate a runtime scalar uniform head weight for uniform_query_weight."""
    if not uniform_query_weight:
        if isinstance(weight, (int, float)):
            raise ValueError("scalar weights require uniform_query_weight=True")
        return weight
    if weight is None:
        return 1.0
    if isinstance(weight, torch.Tensor):
        raise ValueError(
            "weights must be a finite float or None with uniform_query_weight=True"
        )
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError("uniform query weight must be a finite float or None")
    fp32_max = float.fromhex("0x1.fffffep127")
    if not -fp32_max <= weight <= fp32_max:
        raise ValueError("uniform query weight must be finite and fit in FP32")
    # Fast ReLU halves the weight before applying it to x + abs(x).
    if math_mode == "relu_fast" and 0 < abs(weight) < 2**-125:
        raise ValueError("relu_fast requires zero or a weight of magnitude >= 2**-125")
    return float(weight)
