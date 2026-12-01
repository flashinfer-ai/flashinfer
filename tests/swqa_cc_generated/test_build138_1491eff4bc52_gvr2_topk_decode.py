# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Host-side GVR2 compile guards; requires pytest, PyTorch, and nvidia-cutlass-dsl.

These tests do not launch kernels, so they need no GPU. Executing GVR2 kernels
requires a supported Blackwell or Rubin GPU (SM100, SM103, or SM107).
"""

import pytest

pytest.importorskip("cutlass", minversion="4.7.0", reason="GVR2 requires nvidia-cutlass-dsl")

from flashinfer.topk_varlen.kernels import gvr2_topk_decode as gvr2


@pytest.mark.parametrize(
    ("tpl", "kwargs", "message"),
    [
        pytest.param(
            (256, 1, 1, 256, 1, False, False),
            {"paged": True},
            "paged compile requires the hint-free varlen (decode) tuple",
            id="paged-rejects-legacy-tuple",
        ),
        pytest.param(
            (256, 1, 1, 256, 1, False, False),
            {"prefill": True},
            "prefill compile requires the varlen tuple",
            id="prefill-rejects-legacy-tuple",
        ),
    ],
)
def test_main_compile_rejects_incompatible_mode_tuple(tpl, kwargs, message):
    """Paged decode and prefill modes require the 10-field varlen ABI."""
    with pytest.raises(RuntimeError, match=message):
        gvr2.get_compiled(tpl, **kwargs)


@pytest.mark.parametrize(
    ("compile_fn", "tpl", "kwargs", "message"),
    [
        pytest.param(
            gvr2.get_compiled__reg,
            (256, 1, 1, 1, False, False, False, 1024),
            {"paged": True},
            "reg paged compile requires varlen \+ hint_free \(decode\)",
            id="reg-paged-requires-varlen-hint-free",
        ),
        pytest.param(
            gvr2.get_compiled__reg,
            (256, 1, 1, 1, False, False, False, 1024),
            {"prefill": True},
            "reg prefill requires varlen, hint_free, next_n == 1, cr_shift == 0",
            id="reg-prefill-requires-hint-free-varlen",
        ),
        pytest.param(
            gvr2.get_compiled__clus,
            (1024, 1, 1, 256, 2),
            {"paged": True},
            "clus paged compile requires varlen \+ hint_free",
            id="clus-paged-requires-varlen-hint-free",
        ),
        pytest.param(
            gvr2.get_compiled__regclus,
            (1024, 1, 2),
            {"paged": True},
            "regclus paged compile requires varlen \+ hint_free",
            id="regclus-paged-requires-varlen-hint-free",
        ),
    ],
)
def test_family_compile_guards_reject_invalid_mode_combinations(
    compile_fn, tpl, kwargs, message
):
    """Reject unsupported paged/prefill configurations before compilation."""
    with pytest.raises(RuntimeError, match=message):
        compile_fn(tpl, **kwargs)
