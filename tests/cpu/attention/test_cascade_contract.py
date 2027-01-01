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

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import flashinfer.cascade as cascade_mod


@pytest.mark.parametrize("s_dtype", [torch.float16, torch.bfloat16])
def test_merge_state_in_place_rejects_non_float32_s_before_launch(
    monkeypatch, s_dtype
):
    calls = []
    monkeypatch.setattr(
        cascade_mod,
        "get_cascade_module",
        lambda: SimpleNamespace(
            merge_state_in_place=lambda *args: calls.append(args)
        ),
    )

    v = torch.ones((2, 4, 16), dtype=torch.bfloat16)
    s = torch.zeros((2, 4), dtype=s_dtype)
    v_other = torch.full_like(v, 3.0)
    s_other = torch.zeros((2, 4), dtype=torch.float32)

    with pytest.raises(ValueError, match="s must have dtype torch.float32"):
        cascade_mod.merge_state_in_place(v, s, v_other, s_other)
    assert calls == []


def test_merge_state_in_place_forwards_float32_s_without_copy(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cascade_mod,
        "get_cascade_module",
        lambda: SimpleNamespace(
            merge_state_in_place=lambda *args: calls.append(args)
        ),
    )

    v = torch.ones((2, 4, 16), dtype=torch.float16)
    s = torch.zeros((2, 4), dtype=torch.float32)
    v_other = torch.full_like(v, 2.0)
    s_other = torch.zeros((2, 4), dtype=torch.bfloat16)

    cascade_mod.merge_state_in_place(v, s, v_other, s_other)
    assert len(calls) == 1
    assert calls[0][1] is s
    assert calls[0][3].dtype == torch.float32


def test_no_cuda_initialization():
    repo_root = str(Path(__file__).resolve().parents[3])
    probe = (
        "from types import SimpleNamespace\n"
        "import torch\n"
        "import flashinfer.cascade as cascade_mod\n"
        "cascade_mod.get_cascade_module = lambda: SimpleNamespace("
        "merge_state_in_place=lambda *a: None)\n"
        "v = torch.ones((2, 4, 16), dtype=torch.float16)\n"
        "s_bad = torch.zeros((2, 4), dtype=torch.bfloat16)\n"
        "try:\n"
        "    cascade_mod.merge_state_in_place(v, s_bad, v, s_bad)\n"
        "except ValueError:\n"
        "    pass\n"
        "s_ok = torch.zeros((2, 4), dtype=torch.float32)\n"
        "cascade_mod.merge_state_in_place(v, s_ok, v, s_bad)\n"
        "assert not torch.cuda.is_initialized()\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
