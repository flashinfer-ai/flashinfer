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

"""The launch plan every pipeline module returns for one token count.

A pipeline module exposes ``plan(T, E, K, H, I, EL, num_sms) -> Plan`` (pure host
arithmetic: no allocation, no compilation, no CUDA call) and
``launch(kernels, workspace, params, ...)``. The plan of a token count holds:

* ``key``: the compile key; token counts with equal keys share one compiled
  program set (``build()``);
* ``workspace``: every workspace tensor of the call as
  ``name -> (shape, dtype, fill)``, where ``fill`` is the value the tensor holds
  before its first use (``None``: derived from the other workspace tensors once,
  by the module's ``derive_workspace``). Every counter holds its ``fill`` value
  when a call first reads it, though not necessarily when a call returns: some
  are reset by the last kernel of the call that used them (the routing
  counters), others by the scan kernel of the module's next call, before any
  later kernel of that call reads them (the prefill pipelines' GEMM and
  finalize dependency counters stay set between calls). Either way a workspace
  can be shared by every call (token count and layer) of one module, in stream
  order on one stream;
* ``params``: the launch parameters derived from the token count.

Sizes grow monotonically with the token count, so the workspace of the largest
token count a module serves covers every smaller one: a call uses the leading
elements of each tensor, viewed with the shape its own plan gives.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import torch

WorkspaceSpec = Dict[str, Tuple[Tuple[int, ...], torch.dtype, Optional[int]]]


class Plan(NamedTuple):
    key: Tuple[Any, ...]
    build: Callable[[], Any]
    workspace: WorkspaceSpec
    params: Dict[str, Any]
