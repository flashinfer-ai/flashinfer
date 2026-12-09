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

Softcap + softmax statistics + Gumbel-max sampling of every row, the implementation of
``flashinfer.sampling.softcap_sampling_from_logits`` (its only caller; not public API):

- ``checks``: the API's argument and support checks (its ``@backend_requirement`` common check);
- ``launch``: compile cache, workspaces and launches;
- ``kernels``: the CuTe-DSL kernels for SM90 / SM100 / SM103 (V = 262144);
- ``constants``: every constant they share.

See README.md for the design and numerics.
"""
