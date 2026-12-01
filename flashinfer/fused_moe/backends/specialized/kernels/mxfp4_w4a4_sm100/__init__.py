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

"""Specialized MoE kernel ``mxfp4_w4a4_sm100``: routed MXFP4 x MXFP4 MoE on
SM100 / SM103 with its own weight view (top-k 8, 128 to 384 experts, hidden
4096 to 7168 and intermediate 256 to 2048 in multiples of 256, every token
count up to 16384).

``kernel.py`` holds the guards, the weight-view preparation and the
diagnostics (``stats()``), ``envelope.json`` the served envelope,
``dispatch.py`` the per-call pipeline choice, token buckets and shared
workspaces, and ``programs/`` the CuTe DSL pipelines, imported on first use.
"""

from .kernel import Mxfp4W4a4Sm100Kernel as KERNEL
from .kernel import stats

__all__ = ["KERNEL", "stats"]
