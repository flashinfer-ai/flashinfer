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

import contextlib
from dataclasses import replace
import gc
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from flashinfer.jit import cute_dsl_core
from flashinfer.jit.core import MissingJITCacheError
from flashinfer.prims_ts.batched_gemm import batched_gemm_run as runner
from flashinfer.prims_ts.batched_gemm import compile_cache as gemm_cache
from flashinfer.prims_ts.batched_gemm import compile_settings
from flashinfer.prims_ts.batched_gemm.batched_gemm_config import make_config
from tests.cpu.prims_ts.test_moe_compile_cache import _fake_launch_io

pytestmark = pytest.mark.cpu_only


def _io(**options):
    io = _fake_launch_io()
    io["cfg"] = make_config(sm_arch=107, **options)
    return io


def test_standalone_gemm_respects_disabled_jit_on_cache_miss(monkeypatch, tmp_path):
    from cutlass.cutlass_dsl import CuTeDSL

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm107a")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", raising=False)
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_COMPILE_OPTIONS", "--opt-level 2")
    monkeypatch.setenv("CUTE_DSL_KEEP_PTX", "0")
    environment = CuTeDSL._get_dsl().envar
    arch_field = "_arch" if "_arch" in vars(environment) else "arch"
    monkeypatch.setattr(environment, arch_field, "sm_107a")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(gemm_cache, "_kernel_source_sha256", lambda: "sources")
    prepare = mock.Mock()
    descriptor_bytes = b"descriptor preparation object"
    descriptor_compiler = mock.Mock(
        return_value=SimpleNamespace(dump_to_object=lambda _: descriptor_bytes)
    )
    monkeypatch.setattr(runner.cute, "compile", descriptor_compiler)

    def load_object(self, path):
        contents = path.read_bytes()
        return prepare if contents == descriptor_bytes else contents

    monkeypatch.setattr(
        cute_dsl_core.JitSpecCuteDsl,
        "_load_object",
        load_object,
    )
    object_bytes = b"standalone GEMM object"
    compiler = mock.Mock(
        return_value=SimpleNamespace(dump_to_object=lambda _: object_bytes)
    )
    monkeypatch.setattr(runner, "_compile_gemm", compiler)
    io = _io()

    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    with pytest.raises(MissingJITCacheError) as miss:
        runner._compile_for_launch(io, None)
    assert miss.value.spec.module_name == "prims_ts_batched_gemm"
    assert miss.value.spec.kernel_name.startswith("prepare_descriptors_")
    descriptor_compiler.assert_not_called()
    compiler.assert_not_called()

    monkeypatch.delenv("FLASHINFER_DISABLE_JIT")
    assert runner._compile_for_launch(io, None) == object_bytes
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    fresh_io = _io()
    assert runner._compile_for_launch(fresh_io, None) == object_bytes
    assert prepare.call_count == 2
    assert fresh_io["tma_desc_storage_dp"] is not io["tma_desc_storage_dp"]
    next(tmp_path.rglob("gemm_sm*.o")).unlink()
    with pytest.raises(MissingJITCacheError) as gemm_miss:
        runner._compile_for_launch(_io(), None)
    assert gemm_miss.value.spec.kernel_name.startswith("gemm_")

    # The standalone kernel may inspect raw fields that MoE normalizes.
    raw_x = io["cfg"].preferred_cluster_shape[0]
    explicit_cluster_io = _io(cluster_dim_x=raw_x)
    assert (
        explicit_cluster_io["cfg"].compile_signature() == io["cfg"].compile_signature()
    )
    with pytest.raises(MissingJITCacheError) as implicit_miss:
        runner._compile_for_launch(_io(), None, reencode_tma=True)
    with pytest.raises(MissingJITCacheError) as explicit_miss:
        runner._compile_for_launch(explicit_cluster_io, None, reencode_tma=True)
    implicit_name = implicit_miss.value.spec.kernel_name
    explicit_name = explicit_miss.value.spec.kernel_name
    assert implicit_name.startswith("gemm_") and explicit_name.startswith("gemm_")
    assert implicit_name != explicit_name
    descriptor_compiler.assert_called_once()
    compiler.assert_called_once()


@pytest.mark.parametrize(
    "require_persistent,has_entry_point",
    [(False, True), (True, True), (False, False)],
    ids=["usable-kernel", "prefill", "no-entry-point"],
)
def test_standalone_gemm_handles_reload_failure(
    monkeypatch, tmp_path, require_persistent, has_entry_point
):
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(runner, "prims_ts_compile_dump_requested", lambda _: False)
    loader = mock.Mock(side_effect=OSError("injected reload failure"))
    monkeypatch.setattr(cute_dsl_core.JitSpecCuteDsl, "_load_object", loader)
    compiled = mock.Mock(capi_func=object() if has_entry_point else None)
    compiled.dump_to_object.return_value = b"standalone GEMM object"
    compiler = mock.Mock(return_value=compiled)
    monkeypatch.setattr(runner, "_compile_gemm", compiler)

    options = dict(reencode_tma=True, require_persistent=require_persistent)
    if require_persistent or not has_entry_point:
        with pytest.raises(OSError, match="injected reload failure"):
            runner._compile_for_launch(_io(), None, **options)
    else:
        assert runner._compile_for_launch(_io(), None, **options) is compiled
    compiler.assert_called_once()
    loader.assert_called_once()


def test_standalone_builds_use_settings_captured_in_the_cache_keys(
    monkeypatch, tmp_path
):
    from cutlass.cutlass_dsl import CuTeDSL

    variables = {
        "FLASHINFER_PRIMS_TS_COMPILE_OPTIONS": ("--opt-level 2", "--opt-level 1"),
        "FLASHINFER_PRIMS_TS_DEBUG_CHECKS": ("0", "1"),
        "FLASHINFER_PRIMS_TS_EXHAUSTIVE_CHECKS": ("0", "1"),
        "FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER": ("0", "1"),
    }
    for name, (before, _) in variables.items():
        monkeypatch.setenv(name, before)
    initial = compile_settings.gemm_compile_settings()
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_107a")
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    compiler_env = CuTeDSL._get_dsl().envar
    arch_field = "_arch" if "_arch" in vars(compiler_env) else "arch"
    monkeypatch.setattr(compiler_env, arch_field, "sm_107a")
    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(gemm_cache, "_kernel_source_sha256", lambda: "sources")
    monkeypatch.setattr(runner, "prims_ts_compile_dump_requested", lambda _: False)

    compiled = mock.Mock()
    compiled.dump_to_object.return_value = b"compiled object"
    monkeypatch.setattr(
        cute_dsl_core.JitSpecCuteDsl, "_load_object", lambda self, _: compiled
    )
    build = cute_dsl_core.JitSpecCuteDsl.build
    disk_name = gemm_cache._disk_kernel_name
    keys, builds = [], []

    def record_key(config, prefix, io, settings):
        keys.append((prefix, settings))
        return disk_name(config, prefix, io, settings)

    def build_after_settings_change(spec):
        for name, (_, after) in variables.items():
            monkeypatch.setenv(name, after)
        return build(spec)

    def compile_kernel(fn, *args, options):
        builds.append((fn, options))
        assert not compile_settings.gemm_debug_checks_enabled()
        assert not compile_settings.gemm_exhaustive_checks_enabled()
        assert not compile_settings.gemm_clc_exit_barrier_required()
        return compiled

    monkeypatch.setattr(gemm_cache, "_disk_kernel_name", record_key)
    monkeypatch.setattr(
        cute_dsl_core.JitSpecCuteDsl, "build", build_after_settings_change
    )
    monkeypatch.setattr(runner.cute, "compile", compile_kernel)
    assert runner._compile_for_launch(_io(), None, reencode_tma=False) is compiled
    assert keys == [("prepare_descriptors", initial), ("gemm", initial)]
    assert builds == [
        (runner.prepare_gemm_descriptors, "--opt-level 2"),
        (runner.gemm, "--opt-level 2"),
    ]
    assert compile_settings.gemm_compile_settings().options == "--opt-level 1"


@pytest.mark.parametrize(
    ("legacy_flag", "options", "environment_options"),
    [
        (True, "--opt-level 2", ""),
        (False, '"--keep-ptx"', ""),
        (False, "--opt-level 2", "dump-ptx-path"),
    ],
)
def test_standalone_gemm_dump_request_bypasses_persistence(
    monkeypatch, legacy_flag, options, environment_options
):
    from cutlass.cutlass_dsl import CuTeDSL

    compiler_environment = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(compiler_environment, "keep_ptx", legacy_flag)
    monkeypatch.setattr(compiler_environment, "compiler_opt", environment_options)
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_COMPILE_OPTIONS", options)
    monkeypatch.setattr(
        runner, "_prepare_tma_descriptors", lambda *args, **kwargs: None
    )
    cache = mock.Mock(side_effect=AssertionError("dump request reached the disk cache"))
    monkeypatch.setattr(gemm_cache, "build_and_load_gemm", cache)
    kernel = object()
    compiler = mock.Mock(return_value=kernel)
    monkeypatch.setattr(runner, "_compile_gemm", compiler)

    io = _io()
    assert runner._compile_for_launch(io, None) is kernel
    compiler.assert_called_once_with(io, None)
    cache.assert_not_called()


@pytest.mark.parametrize("sm_arch", [100, 103])
@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_blackwell_encodes_descriptors_at_launch(monkeypatch, sm_arch, flag):
    if flag is None:
        monkeypatch.delenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", flag)
    io = _fake_launch_io()
    io["cfg"] = make_config(sm_arch=sm_arch)
    assert runner._prepare_tma_descriptors(io, None) is None
    assert runner._compile_arg_tuple(io, None)[23:25] == (None, None)
    assert runner._launch_arg_tuple(io, None)[23:25] == (None, None)
    assert runner._compile_arg_tuple(io, None)[-2] is None
    assert runner._launch_arg_tuple(io, None)[-1] is None
    assert "_tma_descriptor_storage" not in io


@pytest.mark.parametrize(
    "builder", [runner._compile_arg_tuple, runner._launch_arg_tuple]
)
@pytest.mark.parametrize("missing", ["finalize_scale_dp", "finalize_route_dp"])
@pytest.mark.parametrize("null", [False, True])
def test_native_finalize_requires_both_buffers(builder, missing, null):
    io = _io(fuse_moe_finalize=1)
    io.update(finalize_scale_dp=object(), finalize_route_dp=object())
    if null:
        io[missing] = None
    else:
        del io[missing]
    with pytest.raises(ValueError, match=missing):
        builder(io, None)


@pytest.mark.parametrize(
    "builder", [runner._compile_arg_tuple, runner._launch_arg_tuple]
)
@pytest.mark.parametrize("finalize", [0, 1])
def test_finalize_arguments_preserve_explicit_buffers_and_dummy_fallbacks(
    builder, finalize
):
    io = _io(fuse_moe_finalize=finalize)
    if not finalize:
        args = builder(io, None)
        assert args[23] is io["scale_c_dp"] and args[24] is io["route_map_dp"]
    io.update(finalize_scale_dp=object(), finalize_route_dp=object())
    args = builder(io, None)
    assert args[23] is io["finalize_scale_dp"]
    assert args[24] is io["finalize_route_dp"]


@pytest.mark.parametrize("builder", [runner._build_launch_io, runner.reference_check])
def test_standalone_runner_rejects_native_finalize(builder):
    with pytest.raises(ValueError, match="zeroed token output"):
        builder(
            num_experts=1,
            num_tokens=8,
            top_k=1,
            sm_arch=107,
            fuse_moe_finalize=1,
            input_device="cpu",
        )


@pytest.mark.parametrize(
    "builder", [runner._compile_arg_tuple, runner._launch_arg_tuple]
)
@pytest.mark.parametrize("experts", [-1, 0, 1, 2])
def test_single_expert_launch_contract(builder, experts):
    io = _io(dense_single_expert=1)
    io["shape"] = (*io["shape"][:3], experts, io["shape"][4])
    if experts != 1:
        with pytest.raises(ValueError, match="num_experts_dim=1"):
            builder(io, None)
    else:
        builder(io, None)
    io["cfg"] = replace(io["cfg"], dense_single_expert=0)
    if experts > 0:
        builder(io, None)


@pytest.mark.parametrize("failure_stage", ["compile", "prepare"])
def test_descriptor_rebinding_failure_preserves_cached_binding(
    monkeypatch, failure_stage
):
    from cutlass.cutlass_dsl import BaseDSL

    monkeypatch.delenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", raising=False)
    monkeypatch.setattr(BaseDSL, "enable_pyir", contextlib.nullcontext)
    io = _io()
    output_a, output_b = io["c0_dp"], _fake_launch_io(1 << 24)["c0_dp"]
    cached_names = (
        "tma_desc_storage_dp",
        "_tma_descriptor_storage",
        "_tma_descriptor_key",
    )
    fail = False
    preparations = []
    storage_refs = []
    allocate = runner.ctypes.create_string_buffer

    def storage(*args):
        result = allocate(*args)
        storage_refs.append(weakref.ref(result))
        return result

    def compile_prepare(fn, args, cfg, **kwargs):
        preparations.append(args)
        assert args[-1] is not io["tma_desc_storage_dp"]
        if fail and failure_stage == "compile":
            raise RuntimeError("injected compile failure")

        def prepare(args):
            if fail:
                raise RuntimeError("injected prepare failure")

        return prepare

    monkeypatch.setattr(runner.ctypes, "create_string_buffer", storage)
    monkeypatch.setattr(runner.cute, "compile", compile_prepare)
    runner._prepare_tma_descriptors(io, None)
    cached = tuple(io[name] for name in cached_names)
    io["c0_dp"] = output_b
    fail = True
    with pytest.raises(RuntimeError, match="injected"):
        runner._prepare_tma_descriptors(io, None)
    assert all(
        io[name] is value for name, value in zip(cached_names, cached, strict=True)
    )
    gc.collect()
    assert storage_refs[-1]() is None

    io["c0_dp"] = output_a
    runner._prepare_tma_descriptors(io, None)
    assert len(preparations) == 2  # A is still cached after B failed.
    io["c0_dp"] = output_b
    fail = False
    runner._prepare_tma_descriptors(io, None)
    assert len(preparations) == 3
    assert all(
        io[name] is not value for name, value in zip(cached_names, cached, strict=True)
    )
    assert io["tma_desc_storage_dp"] is preparations[-1][-1]


def test_descriptor_mode_is_bound_at_preparation_and_rebinds_safely(monkeypatch):
    from cutlass.cutlass_dsl import BaseDSL

    monkeypatch.delenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", raising=False)
    monkeypatch.setattr(BaseDSL, "enable_pyir", contextlib.nullcontext)
    preparations = []
    monkeypatch.setattr(
        runner.cute, "compile", lambda *args, **kwargs: preparations.append
    )
    io = _io()
    runner._prepare_tma_descriptors(io, None)
    first = io["tma_desc_storage_dp"]
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", "1")
    assert runner._launch_arg_tuple(io, None)[-1] is first

    io["c0_dp"] = _fake_launch_io(1 << 24)["c0_dp"]
    runner._prepare_tma_descriptors(io, None)
    assert len(preparations) == 1
    assert runner._compile_arg_tuple(io, None)[-2] is None
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", "0")
    assert runner._launch_arg_tuple(io, None)[-1] is None

    runner._prepare_tma_descriptors(io, None)
    assert len(preparations) == 2
    assert preparations[-1][4] is io["c0_dp"]
    assert runner._launch_arg_tuple(io, None)[-1] is io["tma_desc_storage_dp"]
    assert io["tma_desc_storage_dp"] is not first


@pytest.mark.parametrize("reencode", [False, True])
def test_executable_rejects_descriptor_mode_change(monkeypatch, reencode):
    calls = []
    io = _io()
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", str(int(reencode)))
    monkeypatch.setattr(runner, "_build_launch_io", lambda **kwargs: io)
    monkeypatch.setattr(
        runner.torch.cuda, "Stream", lambda: SimpleNamespace(cuda_stream=0)
    )

    def prepare(io, stream, *, reencode_tma=None, persist=False):
        io["_reencode_tma"] = (
            runner._env_flag_enabled("FLASHINFER_PRIMS_TS_REENCODE_TMA")
            if reencode_tma is None
            else reencode_tma
        )

    def compile(io, stream):
        prepare(io, stream)
        return lambda *args: calls.append(args)

    monkeypatch.setattr(runner, "_compile_for_launch", compile)
    monkeypatch.setattr(runner, "_prepare_tma_descriptors", prepare)
    executable = runner.compile()
    assert executable.reencode_tma is reencode
    runner.run(executable, io, None)
    assert calls[-1][-1] is (None if reencode else io["tma_desc_storage_dp"])
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", str(int(not reencode)))
    with pytest.raises(ValueError, match="recompile"):
        runner.run(executable, io, None)
    assert len(calls) == 1
    executable = runner.compile()
    runner.run(executable, io, None)
    assert calls[-1][-1] is (io["tma_desc_storage_dp"] if reencode else None)


def test_executable_rejects_configuration_change_before_preparation(monkeypatch):
    monkeypatch.delenv("FLASHINFER_PRIMS_TS_REENCODE_TMA", raising=False)
    io = _io()
    preparations, launches = [], []
    monkeypatch.setattr(runner, "_build_launch_io", lambda **kwargs: io)
    monkeypatch.setattr(
        runner.torch.cuda, "Stream", lambda: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(
        runner, "_compile_for_launch", lambda *args: lambda *args: launches.append(args)
    )
    monkeypatch.setattr(
        runner,
        "_prepare_tma_descriptors",
        lambda *args, **kwargs: preparations.append(args),
    )
    executable = runner.compile()
    assert executable.cfg is io["cfg"]
    io["cfg"] = replace(io["cfg"], fuse_operand_sf_loads=1)
    assert io["cfg"] != executable.cfg
    with pytest.raises(ValueError, match="compiled configuration"):
        runner.run(executable, io, None)
    assert not preparations and not launches

    io["cfg"] = replace(executable.cfg)
    runner.run(executable, io, None)
    assert len(preparations) == len(launches) == 1


@pytest.mark.parametrize("reencode", [False, True])
def test_run_binds_compiled_mode_across_environment_change(monkeypatch, reencode):
    preparations, launches, reads = [], [], []
    monkeypatch.setattr(
        gemm_cache, "build_and_load_gemm", lambda *args, **kwargs: preparations.append
    )
    flag = "FLASHINFER_PRIMS_TS_REENCODE_TMA"
    monkeypatch.setenv(flag, str(int(reencode)))
    read_flag = runner._env_flag_enabled

    def changing_environment(name):
        value = read_flag(name)
        if name == flag:
            reads.append(value)
            monkeypatch.setenv(flag, str(int(not reencode)))
        return value

    monkeypatch.setattr(runner, "_env_flag_enabled", changing_environment)
    io = _io()
    executable = runner._BatchedGemmExecutable(
        compiled_fn=lambda *args: launches.append(args),
        shape=io["shape"],
        cfg=io["cfg"],
        reencode_tma=reencode,
    )
    runner.run(executable, io, None)
    assert reads == [reencode]
    assert io["_reencode_tma"] is reencode
    assert len(preparations) == (0 if reencode else 1)
    assert launches[0][-1] is (None if reencode else io["tma_desc_storage_dp"])
    # The next call still rejects a mode that changed before its initial check.
    with pytest.raises(ValueError, match="recompile"):
        runner.run(executable, io, None)
    assert len(launches) == 1
