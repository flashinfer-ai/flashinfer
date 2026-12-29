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

"""CPU tests for QToken-KV-block-sparse AOT/JIT registration and workspace helpers."""

import contextlib
import sys
import types
from types import SimpleNamespace

import pytest
from packaging.version import Version


def _registered_generators(monkeypatch, sm_capabilities, add_moe=False, cuda="13.0"):
    """Run gen_all_modules with every module generator stubbed to its own name."""
    from flashinfer import aot
    from flashinfer.jit import comm as jit_comm

    for module in (aot, jit_comm):
        for attr in dir(module):
            if (
                attr.startswith("gen_")
                and "_module" in attr
                and attr != "gen_all_modules"
            ):
                spec = SimpleNamespace(name=attr)
                result = [spec] if attr.endswith("_modules") else spec
                monkeypatch.setattr(
                    module, attr, lambda *args, _result=result, **kwargs: _result
                )
    monkeypatch.setattr(aot, "tinygemm2_sm100_has_targets", lambda: True)
    monkeypatch.setattr(aot, "_gen_blackwell_bf16_bmm_aot_specs", lambda caps: [])
    monkeypatch.setattr(aot, "get_cuda_version", lambda: Version(cuda))
    for operator in ("cake_tinygemm2_wgmma", "cake_tinygemm2_tcgen05"):
        monkeypatch.setattr(
            aot,
            operator,
            SimpleNamespace(
                aot_specs=lambda target, _op=operator: [
                    SimpleNamespace(name=f"{_op}:{target}")
                ]
            ),
            raising=False,
        )

    specs = aot.gen_all_modules(
        [],
        [],
        [],
        [],
        [False],
        [],
        sm_capabilities,
        True,
        False,
        False,
        add_moe,
        False,
        True,
        True,
    )
    return {spec.name for spec in specs}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch", ["sm80", "sm89", "sm90", "sm100", "sm103", "sm107", "sm110", "sm120"]
)
def test_q_token_kv_block_sparse_metadata_is_prebuilt_only_for_sm10x(monkeypatch, arch):
    from flashinfer import aot

    registered = _registered_generators(monkeypatch, {arch: True}, add_moe=False)
    assert ("gen_prims_ts_q_token_kv_block_sparse_metadata_module" in registered) == (
        arch in ("sm100", "sm103", "sm107")
    )

    # Registration is part of the attention set and must not depend on add_misc.
    if arch in ("sm100", "sm103", "sm107"):
        specs_no_misc = aot.gen_all_modules(
            [],
            [],
            [],
            [],
            [False],
            [],
            {arch: True},
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        )
        assert any(
            spec.name == "gen_prims_ts_q_token_kv_block_sparse_metadata_module"
            for spec in specs_no_misc
        )


@pytest.mark.cpu_only
def test_q_token_kv_block_sparse_metadata_spec_root_switch_and_aot_load(
    monkeypatch, tmp_path
):
    from flashinfer.jit import core, q_token_kv_block_sparse_metadata as qt_jit

    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    for root in (root_a, root_b):
        root.mkdir()
        (root / "prims_ts_q_token_kv_block_sparse_metadata.cu").write_text("")
        (root / "prims_ts_q_token_kv_block_sparse_metadata_jit_binding.cu").write_text(
            ""
        )

    monkeypatch.setattr(core, "check_cuda_arch", lambda: None)
    monkeypatch.setattr(core, "jit_spec_registry", core.JitSpecRegistry())
    monkeypatch.delenv("FLASHINFER_JIT_LINEINFO", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_DEBUG", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_VERBOSE", raising=False)

    monkeypatch.setattr(qt_jit.jit_env, "FLASHINFER_CSRC_DIR", root_a)
    spec_a = qt_jit.gen_prims_ts_q_token_kv_block_sparse_metadata_module()
    assert spec_a.name == "prims_ts_q_token_kv_block_sparse_metadata_head_aware"
    assert [p.parent for p in spec_a.sources] == [root_a, root_a]
    assert "-lineinfo" not in (spec_a.extra_cuda_cflags or [])
    assert not any(
        flag.startswith("-gencode=") for flag in (spec_a.extra_cuda_cflags or [])
    )

    # Switching FLASHINFER_CSRC_DIR (as aot.generate_jit_specs does) must not return
    # stale cached source paths.
    monkeypatch.setattr(qt_jit.jit_env, "FLASHINFER_CSRC_DIR", root_b)
    spec_b = qt_jit.gen_prims_ts_q_token_kv_block_sparse_metadata_module()
    assert [p.parent for p in spec_b.sources] == [root_b, root_b]

    # An explicit non-default FLASHINFER_CSRC_DIR missing a source must surface
    # that missing source rather than silently falling back to checkout files.
    incomplete_root = tmp_path / "incomplete_root"
    incomplete_root.mkdir()
    (incomplete_root / "prims_ts_q_token_kv_block_sparse_metadata.cu").write_text("")
    monkeypatch.setattr(qt_jit.jit_env, "FLASHINFER_CSRC_DIR", incomplete_root)
    spec_incomplete = qt_jit.gen_prims_ts_q_token_kv_block_sparse_metadata_module()
    assert [p.parent for p in spec_incomplete.sources] == [
        incomplete_root,
        incomplete_root,
    ]
    assert not spec_incomplete.extra_include_dirs

    # Loading with FLASHINFER_DISABLE_JIT=1 must succeed via the AOT artifact
    # without invoking ninja.
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    artifact = core.jit_env.AOTArtifact(
        "sm103a", tmp_path / f"{spec_b.name}.so", ("sm103a",)
    )
    monkeypatch.setattr(core.jit_env, "get_aot_artifacts", lambda name: (artifact,))
    monkeypatch.setattr(core.jit_env, "_target_cuda_architectures", lambda: ("sm103a",))
    loaded = object()
    monkeypatch.setattr(core.JitSpecNvcc, "load", lambda self, so_path=None: loaded)
    monkeypatch.setattr(
        core.JitSpecNvcc,
        "write_ninja",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not compile")),
    )
    assert spec_b.build_and_load() is loaded


@pytest.mark.cpu_only
def test_q_token_wide_metadata_smem_enters_target_device_for_scalar_aot_dispatch(
    monkeypatch,
):
    import torch
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata import (
        metadata as qt_meta,
    )

    active_devices = []
    seen_during_call = []

    @contextlib.contextmanager
    def record_device(idx):
        active_devices.append(idx)
        try:
            yield
        finally:
            active_devices.pop()

    monkeypatch.setattr(torch.cuda, "device", record_device)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(shared_memory_per_block_optin=227 * 1024),
    )

    def fake_wide_smem(group_size, max_seq_len_kv, sparse_block_size):
        assert active_devices == [3]
        seen_during_call.append(active_devices[-1])
        return 64 * 1024

    monkeypatch.setattr(qt_meta, "wide_metadata_smem_bytes", fake_wide_smem)
    qt_meta.validate_wide_metadata_fits(16, 4096, 4, 3)
    assert seen_during_call == [3]
    assert active_devices == []

    # Verify resolve_metadata_module_for_device unwraps heterogeneous proxies
    # on the planned device and returns plain modules untouched.
    plain_module = object()
    monkeypatch.setattr(qt_meta, "get_metadata_module", lambda: plain_module)
    assert qt_meta.resolve_metadata_module_for_device(2) is plain_module
    assert active_devices == []

    resolved_module = object()

    class FakeHeterogeneous:
        def _resolve_for_current_device(self):
            assert active_devices == [2]
            return resolved_module

    monkeypatch.setattr(qt_meta, "get_metadata_module", lambda: FakeHeterogeneous())
    assert qt_meta.resolve_metadata_module_for_device(2) is resolved_module
    assert active_devices == []


@pytest.mark.cpu_only
def test_trace_apply_wrapped_lazy_export_is_not_pinned(monkeypatch):
    import flashinfer

    probe_mod = types.ModuleType("flashinfer._lazy_trace_apply_probe")

    def original():
        return "orig"

    def wrapped():
        return "wrapped"

    wrapped._trace_apply = True
    probe_mod.target = wrapped
    monkeypatch.setitem(sys.modules, probe_mod.__name__, probe_mod)
    rows = dict(flashinfer._LAZY_EXPORTS)
    rows["_lazy_trace_apply_probe_target"] = (probe_mod.__name__, "target")
    monkeypatch.setattr(flashinfer, "_LAZY_EXPORTS", rows)
    try:
        assert flashinfer._lazy_trace_apply_probe_target is wrapped
        assert "_lazy_trace_apply_probe_target" not in vars(flashinfer)
        probe_mod.target = original
        assert flashinfer._lazy_trace_apply_probe_target is original
        assert vars(flashinfer)["_lazy_trace_apply_probe_target"] is original
    finally:
        vars(flashinfer).pop("_lazy_trace_apply_probe_target", None)


@pytest.mark.cpu_only
def test_cached_strided_offsets_reuses_larger_bucket(monkeypatch):
    import torch
    from flashinfer.attention.prims_ts.common import workspace as ws

    monkeypatch.setattr(ws, "STRIDED_OFFSET_CACHE", {})
    big = ws.get_cached_strided_offsets(torch.device("cpu"), count=17, stride=4)
    assert len(ws.STRIDED_OFFSET_CACHE) == 1
    small = ws.get_cached_strided_offsets(torch.device("cpu"), count=5, stride=4)
    assert len(ws.STRIDED_OFFSET_CACHE) == 1
    assert small.data_ptr() == big.data_ptr()
    assert small.tolist() == [0, 4, 8, 12, 16]
