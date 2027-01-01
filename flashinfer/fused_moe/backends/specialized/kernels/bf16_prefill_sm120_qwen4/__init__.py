# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Specialized MoE kernel ``bf16_prefill_sm120_qwen4``: BF16 MoE prefill of
Qwen4-35B-A3B on SM120 GPUs with 188 SMs (256 experts, top-8 routing computed by the
caller, hidden 2048, intermediate 512, SwiGLU).

``kernel.py`` holds the guards, the per-device build, the launch and the
diagnostics (``stats()``); ``workloads.json`` is the token-count allowlist. The
CuTe DSL kernels live in
``flashinfer/fused_moe/cute_dsl/blackwell/bf16_moe_prefill.py`` and are imported
on the first call admitted; device imports stay deferred.
"""

from .kernel import Bf16PrefillSm120Qwen4Kernel as KERNEL
from .kernel import stats

__all__ = ["KERNEL", "stats"]
