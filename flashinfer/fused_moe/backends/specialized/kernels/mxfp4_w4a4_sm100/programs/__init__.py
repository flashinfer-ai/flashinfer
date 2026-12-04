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

"""CuTe DSL pipelines of the ``mxfp4_w4a4_sm100`` kernel, one module each.

Every module exposes ``plan(T, E, K, H, I, EL, num_sms)`` (see ``_plan``) and
``launch(...)``; ``..dispatch`` chooses the module of a call. The modules import
the CuTe DSL at module scope, so they are imported only when a layer builds.
"""
