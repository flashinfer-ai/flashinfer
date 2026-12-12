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

"""Host-only tests of the DDTree round's prompt prefill
(``flashinfer.cake_ddtree_prefill``): its generated programs (``PREFILL_*`` of
``flashinfer.jit.cake_ddtree_round``) against their sources, the programs the
host binds per target and the binding's argument names, the workspace, the
rejections of ``prepare_prefill`` and the AOT registration."""

from __future__ import annotations

import re

import pytest
import torch

from flashinfer import cake_ddtree_prefill as pf
from flashinfer import cake_ddtree_round as host
from flashinfer.jit import cake_ddtree_round as programs
from flashinfer.jit import core as jit_core
from flashinfer.jit.cake_program import GRID_ARGS, TARGET_FLAGS, CakeProgram

pytestmark = pytest.mark.cpu_only

TARGETS = ("sm_110a", "sm_120a", "sm_121a")
CAPABILITY = {"sm_110a": (11, 0), "sm_120a": (12, 0), "sm_121a": (12, 1)}
ALL = ("sm_120a", "sm_121a", "sm_110a")
SM12X = ("sm_120a", "sm_121a")
#: Identifier -> targets of the prefill's programs.
EXPECTED_TARGETS = {
    **dict.fromkeys(
        (
            "PREFILL_RMS",
            "PREFILL_RMS_EMBED",
            "PREFILL_RMS_Y16",
            "PREFILL_CONV",
            "PREFILL_QK_ROPE",
            "PREFILL_ATTN_GATE",
            "PREFILL_ZNORM",
            "PREFILL_DRAFT_RING",
            "PREFILL_QUANT",
            "PREFILL_RMS_P",
            "PREFILL_GDN_AB",
        ),
        ALL,
    ),
    "PREFILL_LM_SM12X": SM12X,
    "PREFILL_LM_SM110": ("sm_110a",),
    "PREFILL_FC_SM120": ("sm_120a",),
    "PREFILL_FC_SM121": ("sm_121a",),
    "PREFILL_FC_SM110": ("sm_110a",),
    **{
        f"PREFILL_E0_{group}_SM{sm}": (f"sm_{sm}a",)
        for group in ("QKV_Z", "QKV", "MIX", "DOWN", "DRAFT_KV")
        for sm in ("120", "121")
    },
    "PREFILL_E2_SM120": ("sm_120a",),
    "PREFILL_E2_SM121": ("sm_121a",),
    **{
        f"PREFILL_LINEAR_{name}_SM110": ("sm_110a",)
        for name in ("Q", "KV", "O", "QKV", "Z", "DOWN")
    },
    "PREFILL_E2_SM110": ("sm_110a",),
}
#: The CTA-pair programs of sm_110a launch clusters of two CTAs.
PAIRS = {
    *(f"PREFILL_LINEAR_{n}_SM110" for n in ("Q", "KV", "O", "QKV", "Z", "DOWN")),
    "PREFILL_E2_SM110",
}


def _pin(monkeypatch, target):
    major, minor = CAPABILITY[target]
    monkeypatch.setattr(
        jit_core.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(major, f"{minor}a")},
    )


def _prefill_programs():
    return [getattr(programs, name) for name in EXPECTED_TARGETS]


def test_programs_follow_the_round():
    names = list(EXPECTED_TARGETS)
    assert tuple(programs.PROGRAMS[11:]) == tuple(_prefill_programs())
    assert len(programs.PROGRAMS) == 11 + len(names)
    for name, targets in EXPECTED_TARGETS.items():
        assert getattr(programs, name).targets == targets, name
    assert len({p.name for p in programs.PROGRAMS}) == len(programs.PROGRAMS)


@pytest.mark.parametrize("target", TARGETS)
def test_program_table_matches_the_sources(monkeypatch, target):
    _pin(monkeypatch, target)
    for name, program in zip(EXPECTED_TARGETS, _prefill_programs(), strict=True):
        if target not in program.targets:
            continue
        assert isinstance(program, CakeProgram)
        assert program.kernel == "kernel_" + program.name
        assert tuple(program.args[-3:]) == GRID_ARGS
        assert set(program.tensors) <= set(program.args)
        assert program.cooperative is False and program.use_pdl is False
        assert program.cluster == ((2, 1, 1) if name in PAIRS else (1, 1, 1)), name
        assert program.needs_device_linking is False
        kernel, binding = (path.read_text() for path in program.source_paths())
        assert re.search(rf"\b{program.kernel}\b", kernel)
        assert f"namespace cake_binding_{program.kernel}" in binding
        assert "griddepcontrol.wait" not in kernel
        spec = program.spec(target)
        flags = [str(flag) for flag in spec.extra_cuda_cflags]
        tail = [*TARGET_FLAGS[target], "--fmad=false", *program.options_for(target)]
        assert flags[-len(tail) :] == tail


class _Entry:
    def __init__(self, program, target):
        self.program, self.target, self.calls = program, target, []

    def __call__(self, *args):
        self.calls.append(args)


@pytest.mark.parametrize("target", TARGETS)
def test_the_host_binds_one_program_per_role(monkeypatch, target):
    monkeypatch.setattr(pf, "_entry", lambda program, t: _Entry(program, t))
    roles = pf._programs(target)
    common = {
        "rms",
        "rms_embed",
        "rms_y16",
        "conv",
        "qk_rope",
        "attn_gate",
        "znorm",
        "ring",
        "quant",
        "rms_p",
    }
    assert common | {"gdn_ab", "lm", "fc", "e2"} <= set(roles)
    if target == "sm_110a":
        assert {r for r in roles if r.startswith("linear_")} == {
            f"linear_{n}" for n in pf._LINEAR_SM110.values()
        }
        assert not any(r.startswith("e0_") for r in roles)
    else:
        assert {r for r in roles if r.startswith("e0_")} == {f"e0_{g}" for g in pf._E0}
        assert not any(r.startswith("linear_") for r in roles)
    for role, bound in roles.items():
        assert target in bound.program.targets, role
        assert bound.params == tuple(bound.program.args[:-3]), role
    # a call by name reaches the binding in its argument order, the grid last
    rms = roles["rms"]
    values = {name: i for i, name in enumerate(rms.params)}
    rms(7, **values)
    assert rms.entry.calls == [(*range(len(rms.params)), 7, 1, 1)]
    with pytest.raises(RuntimeError, match="takes"):
        rms(7, **{**values, "extra": 0})


def test_workspace_spec():
    spec = pf.prefill_workspace_spec(4096)
    assert spec["x"] == ((4096, host.HIDDEN), torch.float16)
    assert spec["xh"] == ((4096, host.INTERMEDIATE // 2), torch.uint8)
    assert spec["taps"] == (
        (host.WINDOW + host.MAX_ACCEPT, host.TAP_DIM),
        torch.float16,
    )
    assert spec["fc"] == ((host.WINDOW, host.HIDDEN), torch.float32)
    assert spec["gdn_slots"] == ((host.GDN_SLOTS,), torch.int32)
    assert spec["attention_float"][0] == (pf.ATTENTION_WORKSPACE,)
    small = pf.prefill_workspace_spec(64)
    assert small["x"][0] == (64, host.HIDDEN) and small["taps"] == spec["taps"]


def test_defaults_per_target():
    assert pf.DEFAULT_CHUNK == {"sm_110a": 4096, "sm_120a": 4096, "sm_121a": 8192}
    assert pf.default_attention_backend("sm_110a") == "cudnn_ragged"
    assert pf.default_attention_backend("sm_120a") == "fa2"
    assert pf.default_attention_backend("sm_121a") == "fa2"


def test_prepare_rejects_before_any_launch(monkeypatch):
    monkeypatch.setattr(host, "target_for", lambda device: "sm_120a")
    with pytest.raises(ValueError, match="kv_cache"):
        pf.prepare_prefill({}, {}, {}, {})
    kv = torch.zeros((1, 2, 1, 64, 1), dtype=torch.float16)
    with pytest.raises(ValueError, match="attention_backend"):
        pf.prepare_prefill({}, {}, {"kv_cache": kv}, {}, attention_backend="flash")
    with pytest.raises(ValueError, match="chunk"):
        pf.prepare_prefill({}, {}, {"kv_cache": kv}, {}, chunk=0)


def test_aot_specs_include_the_prefill(monkeypatch):
    for target in TARGETS:
        _pin(monkeypatch, target)
        names = [spec.name for spec in programs.aot_specs(target)]
        prefill = [
            p.module_name(target) for p in _prefill_programs() if target in p.targets
        ]
        assert prefill and set(prefill) <= set(names)
        assert names[-len(prefill) :] == prefill
