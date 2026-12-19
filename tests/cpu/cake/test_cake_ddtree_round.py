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

"""Host-only tests of the Cake DDTree round (``flashinfer.cake_ddtree_round``):
the generated program table against its sources and the host's argument
order, the stage programs and grids per target, the workspace, the
rejections of ``prepare`` before any launch, and the AOT registration."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch
from packaging.version import Version

from flashinfer import cake_ddtree_round as host
from flashinfer.jit import cake_ddtree_round as programs
from flashinfer.jit import core as jit_core
from flashinfer.jit.cake_program import GRID_ARGS, TARGET_FLAGS, CakeProgram

pytestmark = pytest.mark.cpu_only

TARGETS = ("sm_110a", "sm_120a", "sm_121a")
CAPABILITY = {"sm_110a": (11, 0), "sm_120a": (12, 0), "sm_121a": (12, 1)}
EXPECTED_TARGETS = {
    "DRAFT_SM110": ("sm_110a",),
    "DRAFT_SM12X": ("sm_120a", "sm_121a"),
    "BUILD": ("sm_120a", "sm_121a", "sm_110a"),
    "VERIFY_N32_SM110": ("sm_110a",),
    "VERIFY_N64_SM110": ("sm_110a",),
    "VERIFY_N32_SM120": ("sm_120a",),
    "VERIFY_N32_SM121": ("sm_121a",),
    "VERIFY_N64_SM120": ("sm_120a",),
    "VERIFY_N64_SM121": ("sm_121a",),
    "ACCEPT_N32": ("sm_120a", "sm_121a", "sm_110a"),
    "ACCEPT_N64": ("sm_120a", "sm_121a", "sm_110a"),
}
#: The round's programs, the first eleven of the loader; the prefill's (``PREFILL_*``) follow them
#: (tests/cpu/cake/test_cake_ddtree_prefill.py).
ROUND_PROGRAMS = tuple(getattr(programs, name) for name in EXPECTED_TARGETS)


@pytest.fixture(autouse=True)
def _fresh_capability_cache():
    # target_for caches the capability per device index; the tests below
    # replace the device query, so each starts and ends with an empty cache.
    host._capability.cache_clear()
    yield
    host._capability.cache_clear()


def _pin(monkeypatch, target):
    # The spec checks the build's target architectures; a CPU runner detects
    # none, so pin the one under test.
    major, minor = CAPABILITY[target]
    monkeypatch.setattr(
        jit_core.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(major, f"{minor}a")},
    )


def test_programs_and_targets():
    assert tuple(programs.PROGRAMS[:11]) == ROUND_PROGRAMS
    for name, targets in EXPECTED_TARGETS.items():
        assert getattr(programs, name).targets == targets, name
    assert sum(len(p.targets) for p in ROUND_PROGRAMS) == 18
    for n in host.TREE_SIZES:
        split = getattr(programs, f"VERIFY_N{n}_SM12X")
        assert split == {
            "sm_120a": getattr(programs, f"VERIFY_N{n}_SM120"),
            "sm_121a": getattr(programs, f"VERIFY_N{n}_SM121"),
        }
    assert len({p.name for p in ROUND_PROGRAMS}) == 11


@pytest.mark.parametrize("target", TARGETS)
def test_program_table_matches_the_sources(monkeypatch, target):
    _pin(monkeypatch, target)
    for program in ROUND_PROGRAMS:
        if target not in program.targets:
            continue
        assert isinstance(program, CakeProgram)
        assert program.kernel == "kernel_" + program.name
        assert tuple(program.args[-3:]) == GRID_ARGS
        assert set(program.tensors) <= set(program.args)
        assert program.cooperative is False and program.cluster == (1, 1, 1)
        assert program.needs_device_linking is False
        kernel, binding = (path.read_text() for path in program.source_paths())
        assert re.search(rf"\b{program.kernel}\b", kernel)
        assert re.search(rf"\b{program.kernel}\b", binding)
        assert f"namespace cake_binding_{program.kernel}" in binding
        assert "TVM_FFI_DLL_EXPORT_TYPED_FUNC(run," in binding
        assert '#include "cake_ffi_checks.h"' in binding
        assert "CAKE_KERNEL_SYMBOL" not in kernel + binding
        # Programmatic dependent launch exactly where the device code waits on
        # the previous grid (the draft and the verify).
        assert program.use_pdl == ("griddepcontrol.wait" in kernel)
        spec = program.spec(target)
        flags = [str(flag) for flag in spec.extra_cuda_cflags]
        tail = [*TARGET_FLAGS[target], "--fmad=false", *program.options_for(target)]
        assert flags[-len(tail) :] == tail
        assert "-use_fast_math" not in flags and "--use_fast_math" not in flags
        assert program.module_name(target).startswith(f"{program.name}_{target}_")


def test_digests_differ_per_target():
    for program in programs.PROGRAMS:
        digests = {program.digest(t) for t in program.targets}
        assert len(digests) == len(program.targets), program.name


def test_accept_keeps_fused_multiply_add():
    # The accept's source build passes --fmad=true; every other program none.
    for program in ROUND_PROGRAMS:
        for target in program.targets:
            options = program.options_for(target)
            if program in (programs.ACCEPT_N32, programs.ACCEPT_N64):
                assert options == ("--fmad=true",)
            else:
                assert options == ()


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_tree", host.TREE_SIZES)
def test_stage_programs_take_the_host_arguments(target, n_tree):
    stages = host._stage_programs(target, n_tree)
    assert set(stages) == {"draft", "build", "verify", "accept"}
    for stage, program in stages.items():
        assert target in program.targets
        host._check_args(stage, program)
        assert set(host._SCALARS[stage]) == set(program.args) - set(
            program.tensors
        ) - set(GRID_ARGS)
        assert set(host._VIEWS[stage]) <= set(program.tensors)
    assert stages["build"] is programs.BUILD
    assert stages["accept"] is getattr(programs, f"ACCEPT_N{n_tree}")
    if target == "sm_110a":
        assert stages["draft"] is programs.DRAFT_SM110
        assert stages["verify"] is getattr(programs, f"VERIFY_N{n_tree}_SM110")
    else:
        assert stages["draft"] is programs.DRAFT_SM12X
        assert stages["verify"] is getattr(programs, f"VERIFY_N{n_tree}_SM12X")[target]
    assert stages["draft"].use_pdl and stages["verify"].use_pdl
    assert not stages["build"].use_pdl and not stages["accept"].use_pdl


def test_public_names():
    # The single-stage launch checks no shape, so it stays private.
    assert all(hasattr(host, name) for name in host.__all__)
    assert "prepare_stage" not in host.__all__
    assert not hasattr(host, "prepare_stage")


_SCALAR_TYPES = {"int64_t": int, "double": float}


def _binding_scalars(program) -> dict:
    """The scalar parameters of ``program``'s ``Run`` and their Python types."""
    (binding,) = [p for p in program.source_paths() if p.name.endswith("_binding.cu")]
    (signature,) = re.findall(r"^void Run\((.*)\) \{$", binding.read_text(), re.M)
    params = [param.strip().rsplit(" ", 1) for param in signature.split(",")]
    scalars = {
        name: _SCALAR_TYPES[ctype]
        for ctype, name in params
        if ctype not in ("TensorView", "Optional<TensorView>") and name not in GRID_ARGS
    }
    assert all(name.startswith("a_") for name in scalars), scalars
    return {name[2:]: kind for name, kind in scalars.items()}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_tree", host.TREE_SIZES)
def test_scalar_types_match_the_binding(target, n_tree):
    for stage, program in host._stage_programs(target, n_tree).items():
        assert host._SCALARS[stage] == _binding_scalars(program), stage


def test_a_mismatched_binding_is_refused():
    program = programs.BUILD
    bad = SimpleNamespace(name=program.name, args=tuple(reversed(program.args)))
    with pytest.raises(RuntimeError, match="the host spells"):
        host._check_args("build", bad)


@pytest.mark.parametrize(
    "target,n_tree,message",
    [
        ("sm_100a", 32, "no cubin for sm_100a"),
        ("sm_90a", 64, "no cubin for sm_90a"),
        ("sm_120a", 48, "n_tree must be one of (32, 64), got 48"),
    ],
)
def test_unsupported_stage_programs(target, n_tree, message):
    with pytest.raises((RuntimeError, ValueError), match=re.escape(message)):
        host._stage_programs(target, n_tree)


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3), (8, 9)])
def test_other_devices_have_no_cubin(monkeypatch, capability):
    monkeypatch.setattr(host.torch.cuda, "get_device_capability", lambda _i: capability)
    with pytest.raises(RuntimeError, match=r"no cubin for compute capability"):
        host.target_for(0)


@pytest.mark.parametrize("target", TARGETS)
def test_target_of_each_device(monkeypatch, target):
    monkeypatch.setattr(
        host.torch.cuda, "get_device_capability", lambda _i: CAPABILITY[target]
    )
    assert host.target_for(0) == target


def test_capability_is_queried_once_per_device(monkeypatch):
    calls = []

    def capability(index):
        calls.append(index)
        return (12, 1)

    monkeypatch.setattr(host.torch.cuda, "get_device_capability", capability)
    for _ in range(3):
        assert host.target_for(0) == "sm_121a"
        assert host.target_for(1) == "sm_121a"
    assert calls == [0, 1]


def test_grids():
    assert host.grids(170) == {
        "draft": (170, 1, 1),
        "build": (1, 1, 1),
        "verify": (170, 1, 1),
        "accept": (340, 1, 1),
    }
    with pytest.raises(ValueError, match="sm_count must be positive"):
        host.grids(0)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_tree", host.TREE_SIZES)
def test_workspace_spec(target, n_tree):
    spec = host.workspace_spec(n_tree, 48, target)
    for name, (shape, dtype) in spec.items():
        assert all(isinstance(d, int) and d > 0 for d in shape), (name, shape)
        assert isinstance(dtype, torch.dtype)
    # The barrier words: 17 per draft layer and 2 more, 8 per base layer and 1 more.
    assert spec["bar"] == (
        (17 * host.DRAFT_LAYERS + 2 + 8 * host.BASE_LAYERS + 1,),
        torch.int32,
    )
    assert spec["draft.tk_partials"][0][0] == 48
    assert spec["verify.node_argmax"] == ((host.NODES,), torch.int32)
    assert spec["verify.gdn_stash"] == (
        (host.GDN_SLOTS, host.NODES, host.STASH_CELL),
        torch.uint8,
    )
    assert spec["verify.kv_tree"][0] == (
        host.ATTN_SLOTS,
        2,
        host.KV_HEADS,
        host.NODES,
        host.HEAD_DIM,
    )
    assert spec["accept.out_tokens"] == ((host.MAX_ACCEPT + 1,), torch.int32)
    # The draft's workspace does not depend on the tree size.
    other = host.workspace_spec(96 - n_tree, 48, target)
    assert {k: v for k, v in spec.items() if k.startswith("draft.")} == {
        k: v for k, v in other.items() if k.startswith("draft.")
    }


def _meta(spec):
    return {
        name: torch.empty(shape, dtype=dtype, device="meta")
        for name, (shape, dtype) in spec.items()
    }


def test_prepare_rejects_before_any_launch(monkeypatch):
    monkeypatch.setattr(host.torch.cuda, "get_device_capability", lambda _i: (12, 0))
    monkeypatch.setattr(host, "_sm_count", lambda _i: 48)
    monkeypatch.setattr(host, "_index", lambda _d: 0)
    capacity, vocab = 9216, 248320
    state = _meta(host.state_spec(capacity))
    draft = _meta(host.draft_spec(vocab, capacity))
    base = _meta(host.base_spec(vocab, capacity))
    books = _meta(host.codebook_spec())
    ws = _meta(host.workspace_spec(32, 48, "sm_120a"))
    kwargs = dict(n_tree=32, vocab=vocab, mask_token=248070)
    with pytest.raises(
        ValueError, match=re.escape("n_tree must be one of (32, 64), got 16")
    ):
        host.prepare(draft, base, books, state, ws, **{**kwargs, "n_tree": 16})
    # The kernels rank every lm_head row: a smaller vocabulary would let them
    # emit an id past the embedding tables.
    for other in (1, 128, vocab - 1, vocab + 1):
        with pytest.raises(ValueError, match=f"vocab must equal {vocab} .*got {other}"):
            host.prepare(draft, base, books, state, ws, **{**kwargs, "vocab": other})
    with pytest.raises(ValueError, match="mask_token must be in"):
        host.prepare(draft, base, books, state, ws, **{**kwargs, "mask_token": vocab})
    bad_state = dict(
        state,
        kv_cache=torch.empty((16, 2, 4, 9200, 256), dtype=torch.float16, device="meta"),
    )
    with pytest.raises(ValueError, match="positive multiple of 64, got 9200"):
        host.prepare(draft, base, books, bad_state, ws, **kwargs)
    # The capacity and the device come from the KV cache: a named error first.
    no_kv = {k: v for k, v in state.items() if k != "kv_cache"}
    for bad_state in (no_kv, dict(state, kv_cache=None), dict(state, kv_cache=[0])):
        with pytest.raises(ValueError, match="state lacks a 'kv_cache' tensor"):
            host.prepare(draft, base, books, bad_state, ws, **kwargs)
    missing = {k: v for k, v in draft.items() if k != "fc_W"}
    with pytest.raises(ValueError, match=re.escape("draft lacks ['fc_W']")):
        host.prepare(missing, base, books, state, ws, **kwargs)
    wrong = dict(base, layer_gx=base["layer_gx"].to(torch.float16))
    with pytest.raises(
        ValueError, match=re.escape("base['layer_gx'] must be torch.float32")
    ):
        host.prepare(draft, wrong, books, state, ws, **kwargs)
    small = dict(
        base, rope_base=torch.empty((8192, 64), dtype=torch.float32, device="meta")
    )
    with pytest.raises(
        ValueError,
        match=re.escape("base['rope_base'] must be torch.float32 [9216, 64]"),
    ):
        host.prepare(draft, small, books, state, ws, **kwargs)
    # Every tensor passes the shape checks; the meta device is not the round's.
    with pytest.raises(ValueError, match="is on meta, the round on cuda:0"):
        host.prepare(draft, base, books, state, ws, **kwargs)


def test_check_requires_16_byte_aligned_tensors():
    """The device pass of ``_check`` refuses a contiguous view whose address
    is not 16-byte aligned (the kernels load the tensors in 16-byte vectors),
    the scalars included; aligned views at a nonzero offset pass."""
    spec = {"w": ((4, 8), torch.float16), "n": ((1,), torch.int32)}
    f16 = torch.zeros((64,), dtype=torch.float16)
    i32 = torch.zeros((8,), dtype=torch.int32)
    assert f16.data_ptr() % 16 == 0 and i32.data_ptr() % 16 == 0
    cpu = torch.device("cpu")
    aligned = {"w": f16[8:40].view(4, 8), "n": i32[4:5]}
    for where in (None, cpu):
        host._check(aligned, spec, "draft", where)
    for name, bad in (("w", f16[1:33].view(4, 8)), ("n", i32[1:2])):
        tensors = dict(aligned, **{name: bad})
        assert bad.is_contiguous()
        host._check(tensors, spec, "draft", None)
        with pytest.raises(
            ValueError, match=re.escape(f"draft[{name!r}] must be 16-byte aligned")
        ):
            host._check(tensors, spec, "draft", cpu)


def test_stage_launches_leave_the_draft_barrier_words_zero(monkeypatch):
    """The barrier words at each stage launch, with stand-in launches that add
    one arrival per CTA to their stage's words as the kernels do (the kernels
    never reset them): ``draft()`` zeroes the draft's words before and after
    its launch, ``verify()`` the verify's before its launch, and the draft of
    ``run()`` finds its words zero after any stage call."""
    import contextlib

    import tvm_ffi

    monkeypatch.setattr(host.torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(tvm_ffi, "use_torch_stream", contextlib.nullcontext)
    grid, D = 48, host.DRAFT_BAR
    bar = torch.zeros((host.DRAFT_BAR + host.VERIFY_BAR,), dtype=torch.int32)
    draft_words, verify_words = bar[:D], bar[D:]
    seen = []

    def launch(stage, words):
        def run():
            seen.append((stage, bar.clone()))
            words.add_(grid)

        return run

    launches = {
        "draft": launch("draft", draft_words),
        "build": launch("build", bar[:0]),
        "verify": launch("verify", verify_words),
        "accept": launch("accept", bar[:0]),
    }
    rnd = host.DDTreeRound(
        torch.device("cpu"), "sm_120a", 32, launches, bar, D, None, None
    )

    bar.fill_(7)  # the words earlier launches left
    rnd.draft()
    ((stage, words),) = seen
    assert stage == "draft" and words[:D].eq(0).all() and words[D:].eq(7).all()
    assert draft_words.eq(0).all() and verify_words.eq(7).all()
    rnd.build()
    rnd.accept()
    seen.clear()
    rnd.run()
    assert [s for s, _ in seen] == ["draft", "build", "verify", "accept"]
    assert seen[0][1][:D].eq(0).all()
    assert seen[1][1].eq(0).all() and seen[2][1].eq(0).all()
    assert draft_words.eq(0).all() and verify_words.eq(grid).all()
    seen.clear()
    rnd.verify()
    ((stage, words),) = seen
    assert stage == "verify" and words[D:].eq(0).all()
    assert draft_words.eq(0).all() and verify_words.eq(grid).all()
    seen.clear()
    rnd.draft()
    rnd.run()
    assert seen[1][0] == "draft" and seen[1][1][:D].eq(0).all()


_DL = {
    ("kDLUInt", 8): torch.uint8,
    ("kDLUInt", 32): torch.uint32,
    ("kDLUInt", 64): torch.uint64,
    ("kDLInt", 32): torch.int32,
    ("kDLFloat", 16): torch.float16,
    ("kDLFloat", 32): torch.float32,
}


def _binding_dtypes(program) -> dict:
    """The element type each tensor parameter of ``program``'s binding checks."""
    (binding,) = [p for p in program.source_paths() if p.name.endswith("_binding.cu")]
    found = re.findall(
        r"check_dtype\(a_(\w+?)(?:\.value\(\))?, DLDataType\{(kDL\w+), (\d+), 1\}",
        binding.read_text(),
    )
    return {name: _DL[(code, int(bits))] for name, code, bits in found}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("n_tree", host.TREE_SIZES)
def test_prepare_passes_the_binding_dtypes(monkeypatch, target, n_tree):
    """Every tensor ``prepare`` binds (after the host's views) has the element
    type the generated binding checks, and every checked tensor is bound."""
    monkeypatch.setattr(
        host.torch.cuda, "get_device_capability", lambda _i: CAPABILITY[target]
    )
    monkeypatch.setattr(host, "_sm_count", lambda _i: 48)
    monkeypatch.setattr(host, "_index", lambda _d: 0)
    monkeypatch.setattr(host, "_check", lambda *a, **k: None)
    monkeypatch.setattr(host, "_entry", lambda program, target: None)
    capacity, vocab = 9216, 248320
    rnd = host.prepare(
        _meta(host.draft_spec(vocab, capacity)),
        _meta(host.base_spec(vocab, capacity)),
        _meta(host.codebook_spec()),
        _meta(host.state_spec(capacity)),
        _meta(host.workspace_spec(n_tree, 48, target)),
        n_tree=n_tree,
        vocab=vocab,
        mask_token=248070,
    )
    for stage, launch in rnd._launches.items():
        want = _binding_dtypes(launch.program)
        bound = {}
        for name, value in zip(host._PARAMS[stage], launch.args, strict=False):
            if isinstance(value, torch.Tensor):
                bound[name] = value.dtype
            elif value is None:  # an optional tensor the round does not pass
                assert name in ("cand_token", "cand_logp", "cand_state"), name
                want.pop(name)
        assert bound == want, (
            stage,
            {
                k: (bound.get(k), want.get(k))
                for k in set(bound) | set(want)
                if bound.get(k) != want.get(k)
            },
        )
        assert launch.args[len(host._PARAMS[stage]) :] == host.grids(48)[stage]


@pytest.mark.parametrize("target", TARGETS)
def test_prepare_binds_only_the_specified_tensors(monkeypatch, target):
    """Mappings that hold more than their specification are accepted, and only
    the specified tensors are bound: extra keys that spell another group's
    tensor (a workspace ``draft.embedding``, a codebook ``base_len``) change no
    launch argument."""
    monkeypatch.setattr(
        host.torch.cuda, "get_device_capability", lambda _i: CAPABILITY[target]
    )
    monkeypatch.setattr(host, "_sm_count", lambda _i: 48)
    monkeypatch.setattr(host, "_index", lambda _d: 0)
    monkeypatch.setattr(host, "_entry", lambda program, target: None)
    check = host._check

    def shapes_only(tensors, spec, what, device):
        # The meta tensors are on no CUDA device: the shape pass only.
        if device is None:
            check(tensors, spec, what, None)

    monkeypatch.setattr(host, "_check", shapes_only)
    bound = {}

    class Recording(host._Launch):
        # Each stage's values by name, before the binding's dtype views.
        def __init__(self, stage, program, target, values, grid):
            bound[stage] = dict(values)
            super().__init__(stage, program, target, values, grid)

    monkeypatch.setattr(host, "_Launch", Recording)
    capacity, vocab = 9216, 248320
    draft = _meta(host.draft_spec(vocab, capacity))
    base = _meta(host.base_spec(vocab, capacity))
    books = _meta(host.codebook_spec())
    state = _meta(host.state_spec(capacity))
    ws = _meta(host.workspace_spec(32, 48, target))
    specified = {
        id(t) for group in (draft, base, books, state, ws) for t in group.values()
    }
    ws_extras = ("draft.embedding", "draft.lm_W", "verify.embedding", "verify.lm_W")
    ws_extras += ("tree.lm_W", "tree.support_ids", "verify.base_len")
    extras = []
    for group, keys in (
        (draft, ("unused", "anchor_token")),
        (base, ("node_token", "bar")),
        (books, ("base_len", "anchor_token")),
        (ws, ws_extras),
    ):
        for key in keys:
            group[key] = torch.empty((4,), dtype=torch.float64, device="meta")
            extras.append(id(group[key]))
    host.prepare(
        draft, base, books, state, ws, n_tree=32, vocab=vocab, mask_token=248070
    )
    assert set(bound) == {"draft", "build", "verify", "accept"}
    for stage, values in bound.items():
        for name in host._PARAMS[stage]:
            value = values[name]
            if isinstance(value, torch.Tensor):
                assert id(value) not in extras, (stage, name)
                # The barrier words and the selector rows are the host's slices
                # of the specified bar and z16.
                if name not in ("bar", "selector_z"):
                    assert id(value) in specified, (stage, name)


# --- AOT registration -----------------------------------------------------------


def _registered(monkeypatch, sm_capabilities):
    from flashinfer import aot

    calls = []
    monkeypatch.setattr(
        aot,
        "gen_cake_ddtree_round_aot_modules",
        lambda target: calls.append(target) or [],
    )
    for attr in dir(aot):
        if (
            attr.startswith("gen_")
            and "_module" in attr
            and attr not in ("gen_all_modules", "gen_cake_ddtree_round_aot_modules")
        ):
            result = (
                [SimpleNamespace(name=attr)]
                if attr.endswith("_modules")
                else SimpleNamespace(name=attr)
            )
            monkeypatch.setattr(aot, attr, lambda *a, _r=result, **k: _r)
        elif attr.startswith("_gen_") and attr.endswith("_aot_specs"):
            # The other families' per-target spec lists (their number changes
            # as families land); none of them builds anything here.
            monkeypatch.setattr(aot, attr, lambda *a, **k: [])
    monkeypatch.setattr(aot, "get_cuda_version", lambda: Version("13.5"))
    aot.gen_all_modules(
        [],
        [],
        [],
        [],
        [False],
        [],
        sm_capabilities,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    )
    return calls


@pytest.mark.parametrize(
    "caps,expected",
    [
        ({"sm110a_exact": True}, ["sm_110a"]),
        ({"sm120a_exact": True}, ["sm_120a"]),
        ({"sm121a_exact": True}, ["sm_121a"]),
        (
            {"sm110a_exact": True, "sm120a_exact": True, "sm121a_exact": True},
            ["sm_110a", "sm_120a", "sm_121a"],
        ),
        # Family or non-exact targets do not register the exact-target programs.
        ({"sm110": True, "sm120": True, "sm120f": True, "sm121": True}, []),
        ({"sm100a_exact": True, "sm100": True}, []),
    ],
)
def test_aot_registers_each_exact_target(monkeypatch, caps, expected):
    assert _registered(monkeypatch, caps) == expected


def test_aot_specs_per_target(monkeypatch):
    for target in TARGETS:
        _pin(monkeypatch, target)
        names = [spec.name for spec in programs.aot_specs(target)]
        expected = [
            p.module_name(target) for p in programs.PROGRAMS if target in p.targets
        ]
        assert names == expected
        round_names = [
            p.module_name(target) for p in ROUND_PROGRAMS if target in p.targets
        ]
        assert names[: len(round_names)] == round_names and len(round_names) == 6
