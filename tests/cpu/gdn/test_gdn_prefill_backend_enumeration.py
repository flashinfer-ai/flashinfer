# Copyright (c) 2026 by FlashInfer team.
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

"""Host-only backend enumeration tests for ``chunk_gated_delta_rule``."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from flashinfer import gdn_prefill
from flashinfer.gdn_prefill import (
    GDNPrefillBackend,
    chunk_gated_delta_rule,
    gdn_prefill_supported_backends,
)


@pytest.mark.cpu_only
def test_top_level_exports_without_cute_dsl() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["cutlass"] = None
import flashinfer as fi
assert fi.chunk_gated_delta_rule is fi.gdn_prefill.chunk_gated_delta_rule
routes = fi.gdn_prefill_supported_backends(
    device_capability=(9, 0), cuda_version=(12, 8), check_runtime_availability=False
)
assert all(isinstance(r, fi.GDNPrefillBackend) for r in routes)
assert tuple(r.name for r in routes) == ("flashinfer_non_cp", "flashinfer_cp")
assert fi.gdn_prefill_supported_backends(device_capability=(10, 0)) == ()
""",
        ],
        check=True,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "version, has_gdn, expected",
    [("1.30", True, False), ("1.31", False, False), ("1.31", True, True)],
)
def test_cudnn_frontend_requires_gdn(monkeypatch, version, has_gdn, expected) -> None:
    from flashinfer.cudnn import linear_attention

    graph = SimpleNamespace()
    if has_gdn:
        graph.gdn = lambda: None
    monkeypatch.setattr(
        linear_attention, "cudnn", SimpleNamespace(__version__=version, pygraph=graph)
    )
    assert gdn_prefill._cudnn_gdn_frontend_available.__wrapped__() is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("checkpoint_every_n_tokens", [0, 64, 128])
def test_sm90_enumerates_non_cp_and_cp_routes(checkpoint_every_n_tokens: int) -> None:
    routes = gdn_prefill_supported_backends(
        device_capability=(9, 0),
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        check_runtime_availability=False,
    )
    assert routes == (
        GDNPrefillBackend(
            name="flashinfer_non_cp",
            backend="flashinfer",
            use_cp=False,
            implementation="chunk_gated_delta_rule_sm90",
        ),
        GDNPrefillBackend(
            name="flashinfer_cp",
            backend="flashinfer",
            use_cp=True,
            implementation="cp_delta_rule_dsl_sm90",
        ),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "use_cp, expected_names",
    [
        (False, ("flashinfer_non_cp",)),
        (True, ("flashinfer_cp",)),
        ("auto", ("flashinfer_non_cp", "flashinfer_cp")),
    ],
)
def test_sm90_use_cp_filter(use_cp, expected_names: tuple[str, ...]) -> None:
    routes = gdn_prefill_supported_backends(
        device_capability=(9, 0),
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=64,
        use_cp=use_cp,
        check_runtime_availability=False,
    )
    assert tuple(r.name for r in routes) == expected_names


@pytest.mark.cpu_only
def test_sm90_runtime_availability_filtering(monkeypatch) -> None:
    monkeypatch.setattr(gdn_prefill, "_HAS_GDN_DSL", True)
    monkeypatch.setattr(gdn_prefill, "is_cute_dsl_arch_supported", lambda *a, **k: True)
    monkeypatch.setattr(gdn_prefill, "chunk_gated_delta_rule_sm90", object())
    monkeypatch.setattr(gdn_prefill, "cp_delta_rule_dsl_sm90", object())
    routes = gdn_prefill_supported_backends(
        device_capability=(9, 0),
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=64,
        check_runtime_availability=True,
    )
    assert tuple(r.name for r in routes) == ("flashinfer_non_cp", "flashinfer_cp")

    monkeypatch.setattr(gdn_prefill, "cp_delta_rule_dsl_sm90", None)
    routes = gdn_prefill_supported_backends(
        device_capability=(9, 0),
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=64,
        check_runtime_availability=True,
    )
    assert tuple(r.name for r in routes) == ("flashinfer_non_cp",)

    monkeypatch.setattr(
        gdn_prefill, "is_cute_dsl_arch_supported", lambda *a, **k: False
    )
    routes = gdn_prefill_supported_backends(
        device_capability=(9, 0),
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=64,
        check_runtime_availability=True,
    )
    assert routes == ()


@pytest.mark.cpu_only
@pytest.mark.parametrize("error", [RuntimeError, FileNotFoundError])
def test_cake_nvcc_probe_failure_is_cached(monkeypatch, error) -> None:
    from flashinfer.jit import cake_gdn

    calls = 0

    def missing_nvcc():
        nonlocal calls
        calls += 1
        raise error("missing CUDA toolchain")

    monkeypatch.setattr(cake_gdn, "_nvcc_identity", missing_nvcc)
    cake_gdn.nvcc_available.cache_clear()
    try:
        assert not cake_gdn.nvcc_available("sm_100a")
        assert not cake_gdn.nvcc_available("sm_100a")
        assert calls == 1
    finally:
        cake_gdn.nvcc_available.cache_clear()


@pytest.mark.cpu_only
def test_cake_nvcc_probe_is_target_specific(monkeypatch) -> None:
    from flashinfer.jit import cake_gdn

    def dry_run(args, **kwargs):
        assert "--dryrun" in args
        return SimpleNamespace(
            returncode=0 if "--gpu-architecture=sm_100a" in args else 1
        )

    monkeypatch.setattr(cake_gdn, "_nvcc_identity", lambda: ("nvcc", "12.8"))
    monkeypatch.setattr(cake_gdn.subprocess, "run", dry_run)
    cake_gdn.nvcc_available.cache_clear()
    try:
        assert cake_gdn.nvcc_available("sm_100a")
        assert not cake_gdn.nvcc_available("sm_103a")
        assert not cake_gdn.nvcc_available("sm_107a")
    finally:
        cake_gdn.nvcc_available.cache_clear()


@pytest.mark.cpu_only
@pytest.mark.parametrize("suffix", ["", "_bf16"])
def test_cake_cp_cache_requires_each_dispatched_t_kernel(monkeypatch, suffix) -> None:
    from flashinfer.jit import cake_gdn_cp_backend as cp

    arch = "sm_103a"
    kernels = cp.KERNELS[arch]
    plain = f"t_precompute{suffix}"
    cu32 = f"{plain}_cu32"
    loaded = {
        (kernels[name], arch)
        for name in (
            plain,
            f"mn_precompute{suffix}",
            "state_fixup_simt_row4",
            f"cp_prefill_generic{suffix}",
        )
    }
    monkeypatch.setattr(cp, "_loaded_programs", loaded)
    monkeypatch.setattr(cp.jit_env, "get_aot_artifacts", lambda name: ())
    assert not cp.has_cached_gdn_cp_route(arch, 0)
    loaded.add((kernels[cu32], arch))
    assert cp.has_cached_gdn_cp_route(arch, 0)
    loaded.remove((kernels[plain], arch))
    assert not cp.has_cached_gdn_cp_route(arch, 0)

    # Without a cu32 program, dispatch stages int32 offsets for the plain kernel.
    loaded.add((kernels[plain], arch))
    monkeypatch.delitem(kernels, cu32)
    assert cp.has_cached_gdn_cp_route(arch, 0)


@pytest.mark.cpu_only
def test_cake_cp_cached_stages(monkeypatch) -> None:
    from flashinfer.jit import cake_gdn_cp_backend as cp

    arch = "sm_103a"
    kernels = cp.KERNELS[arch]
    loaded = {
        (kernels[name], arch)
        for name in (
            "t_precompute",
            "t_precompute_cu32",
            "mn_precompute",
            "state_fixup_simt_row4",
            "cp_prefill_bf16",
        )
    }
    monkeypatch.setattr(cp, "_loaded_programs", loaded)
    monkeypatch.setattr(cp.jit_env, "get_aot_artifacts", lambda name: ())
    assert not cp.has_cached_gdn_cp_route(arch, 0)
    loaded.add((kernels["cp_prefill_generic"], arch))
    assert cp.has_cached_gdn_cp_route(arch, 0)
    assert not cp.has_cached_gdn_cp_route("sm_100a", 0)
    assert not cp.has_cached_gdn_cp_route(arch, 64)
    gather = kernels["state_gather_fp32_int64"]
    monkeypatch.setattr(
        cp.jit_env,
        "get_aot_artifacts",
        lambda name: (object(),) if name == f"cake_gdn_cp_{gather}_{arch}" else (),
    )
    assert cp.has_cached_gdn_cp_route(arch, 64)
    loaded.remove((kernels["cp_prefill_generic"], arch))
    loaded.add((kernels["cp_prefill"], arch))
    assert not cp.has_cached_gdn_cp_route(arch, 64)
    assert cp.has_cached_gdn_cp_route(arch, 128)


@pytest.mark.cpu_only
def test_runtime_unavailable_branches_for_cake_cudnn_and_cute_dsl(monkeypatch) -> None:
    from flashinfer.jit import cake_gdn_cp_backend as cp

    monkeypatch.setattr(gdn_prefill, "_HAS_GDN_DSL", True)
    monkeypatch.setattr(gdn_prefill, "is_cute_dsl_arch_supported", lambda *a, **k: True)
    monkeypatch.setattr(gdn_prefill, "chunk_gated_delta_rule_sm100", object())
    monkeypatch.setattr(gdn_prefill, "cp_delta_rule_dsl_sm100", object())
    monkeypatch.setattr(gdn_prefill, "_CAKE_GDN_AVAILABLE", True)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setattr(
        cp, "has_cached_gdn_cp_route", lambda arch, checkpointing: False
    )
    cake = SimpleNamespace(nvcc_available=lambda arch, compiler: True)
    monkeypatch.setattr(gdn_prefill, "_cake_gdn", cake)
    monkeypatch.setattr(gdn_prefill, "_chunk_gated_delta_rule_gdn_cp_sm100", object())
    monkeypatch.setattr(gdn_prefill, "_cudnn_gdn_frontend_available", lambda: True)

    all_ready = gdn_prefill_supported_backends(
        device_capability=(10, 0),
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=0,
        check_runtime_availability=True,
    )
    assert tuple(r.name for r in all_ready) == (
        "flashinfer_non_cp",
        "flashinfer_cp",
        "cake_gdn_non_cp",
        "cake_gdn_cp",
        "cudnn",
    )

    cake.nvcc_available = lambda arch, compiler: pytest.fail(
        "unexpected compiler probe"
    )
    assert (
        gdn_prefill_supported_backends(
            device_capability=(10, 0),
            cuda_version=(13, 0),
            check_runtime_availability=False,
        )
        == all_ready
    )
    cake.nvcc_available = lambda arch, compiler: False
    no_nvcc = gdn_prefill_supported_backends(
        device_capability=(10, 0), cuda_version=(13, 0)
    )
    assert no_nvcc == tuple(r for r in all_ready if r.backend != "cake_gdn")
    monkeypatch.setattr(cp, "has_cached_gdn_cp_route", lambda arch, checkpointing: True)
    warm = gdn_prefill_supported_backends(
        device_capability=(10, 0), cuda_version=(13, 0)
    )
    assert warm == tuple(r for r in all_ready if r.name != "cake_gdn_non_cp")
    cake.nvcc_available = lambda arch, compiler: True

    monkeypatch.setattr(gdn_prefill, "_CAKE_GDN_AVAILABLE", False)
    no_cake = gdn_prefill_supported_backends(
        device_capability=(10, 0),
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=0,
        check_runtime_availability=True,
    )
    assert tuple(r.name for r in no_cake) == (
        "flashinfer_non_cp",
        "flashinfer_cp",
        "cake_gdn_cp",
        "cudnn",
    )

    monkeypatch.setattr(gdn_prefill, "_cudnn_gdn_frontend_available", lambda: False)
    no_cake_no_cudnn = gdn_prefill_supported_backends(
        device_capability=(10, 0),
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=0,
        check_runtime_availability=True,
    )
    assert tuple(r.name for r in no_cake_no_cudnn) == (
        "flashinfer_non_cp",
        "flashinfer_cp",
        "cake_gdn_cp",
    )

    monkeypatch.setattr(
        gdn_prefill, "is_cute_dsl_arch_supported", lambda *a, **k: False
    )
    no_cute_dsl = gdn_prefill_supported_backends(
        device_capability=(10, 0),
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=0,
        check_runtime_availability=True,
    )
    assert tuple(r.name for r in no_cute_dsl) == ("cake_gdn_cp",)


@pytest.mark.cpu_only
def test_missing_cake_gdn_raises_runtime_error_in_public_api(monkeypatch) -> None:
    monkeypatch.setattr(gdn_prefill, "_CAKE_GDN_AVAILABLE", False)
    monkeypatch.setattr(gdn_prefill, "_cake_gdn", None)
    dummy = torch.empty((1, 1, 128), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Cake GDN backend is not installed"):
        chunk_gated_delta_rule(
            dummy,
            dummy,
            dummy,
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int64),
            backend="cake_gdn",
        )


@pytest.mark.cpu_only
def test_sm100_checkpointing_excludes_cudnn_and_keeps_cake_and_native() -> None:
    no_ckpt = gdn_prefill_supported_backends(
        device_capability=(10, 0),
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=0,
        check_runtime_availability=False,
    )
    assert tuple(r.name for r in no_ckpt) == (
        "flashinfer_non_cp",
        "flashinfer_cp",
        "cake_gdn_non_cp",
        "cake_gdn_cp",
        "cudnn",
    )

    with_ckpt = gdn_prefill_supported_backends(
        device_capability=(10, 0),
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=64,
        check_runtime_availability=False,
    )
    assert tuple(r.name for r in with_ckpt) == (
        "flashinfer_non_cp",
        "flashinfer_cp",
        "cake_gdn_non_cp",
        "cake_gdn_cp",
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
def test_sm100_family_enumerates_stable_routes_and_excludes_experimental(
    capability: tuple[int, int],
) -> None:
    no_ckpt = gdn_prefill_supported_backends(
        device_capability=capability,
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=0,
        check_runtime_availability=False,
    )
    assert tuple(r.name for r in no_ckpt) == (
        "flashinfer_non_cp",
        "flashinfer_cp",
        "cake_gdn_non_cp",
        "cake_gdn_cp",
        "cudnn",
    )
    assert "qla_cute" not in {r.backend for r in no_ckpt}

    with_ckpt = gdn_prefill_supported_backends(
        device_capability=capability,
        cuda_version=(13, 0),
        checkpoint_every_n_tokens=64,
        check_runtime_availability=False,
    )
    assert tuple(r.name for r in with_ckpt) == (
        "flashinfer_non_cp",
        "flashinfer_cp",
        "cake_gdn_non_cp",
        "cake_gdn_cp",
    )
    assert "qla_cute" not in {r.backend for r in with_ckpt}


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_sm100_cuda12_no_ckpt_excludes_dsl_but_keeps_cake_and_cudnn(
    capability: tuple[int, int],
) -> None:
    routes = gdn_prefill_supported_backends(
        device_capability=capability,
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=0,
        check_runtime_availability=False,
    )
    assert tuple(r.name for r in routes) == ("cake_gdn_non_cp", "cake_gdn_cp", "cudnn")


@pytest.mark.cpu_only
def test_sm100_cuda12_excludes_sm100_dsl_but_keeps_cake() -> None:
    routes = gdn_prefill_supported_backends(
        device_capability=(10, 0),
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=64,
        check_runtime_availability=False,
    )
    assert tuple(r.name for r in routes) == ("cake_gdn_non_cp", "cake_gdn_cp")


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
@pytest.mark.parametrize("checkpoint_every_n_tokens", [0, 64])
def test_sm12x_enumerates_only_stable_flashinfer_routes(
    capability: tuple[int, int], checkpoint_every_n_tokens: int
) -> None:
    routes = gdn_prefill_supported_backends(
        device_capability=capability,
        cuda_version=(12, 8),
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        check_runtime_availability=False,
    )
    assert routes == (
        GDNPrefillBackend(
            name="flashinfer_non_cp",
            backend="flashinfer",
            use_cp=False,
            implementation="chunk_gated_delta_rule_sm120",
        ),
        GDNPrefillBackend(
            name="flashinfer_cp",
            backend="flashinfer",
            use_cp=True,
            implementation="cp_delta_rule_dsl_sm120",
        ),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "device_name, num_sms, work, expected",
    [
        ("NVIDIA H200", 132, 24, True),
        ("NVIDIA H200", 132, 65, True),
        ("NVIDIA H200", 132, 66, False),
        ("NVIDIA H20", 78, 24, True),
        ("NVIDIA H20", 78, 38, True),
        ("NVIDIA H20", 78, 39, False),
    ],
)
def test_sm90_should_use_cp_host_boundaries(
    device_name: str, num_sms: int, work: int, expected: bool
) -> None:
    pytest.importorskip("cutlass.cute")
    from flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper import should_use_cp_host

    assert should_use_cp_host(work, num_sms, device_name, (9, 0)) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad_ckpt", [-64, 32, True])
def test_invalid_checkpoint_interval_rejected(bad_ckpt) -> None:
    with pytest.raises(ValueError, match="checkpoint_every_n_tokens"):
        gdn_prefill_supported_backends(
            device_capability=(9, 0),
            checkpoint_every_n_tokens=bad_ckpt,
            check_runtime_availability=False,
        )


@pytest.mark.cpu_only
def test_invalid_use_cp_rejected() -> None:
    with pytest.raises(ValueError, match="use_cp"):
        gdn_prefill_supported_backends(
            device_capability=(9, 0),
            use_cp="invalid",  # type: ignore[arg-type]
            check_runtime_availability=False,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "bad_capability", [(9,), (9, 0, 0), (True, 0), (9.5, 0), (9, "0"), [9, 0], 90]
)
def test_invalid_device_capability_rejected(bad_capability) -> None:
    with pytest.raises(ValueError, match="device_capability"):
        gdn_prefill_supported_backends(
            device_capability=bad_capability,
            check_runtime_availability=False,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "bad_cuda_version", [(12,), (12, 8, 1), (12, False), (12.5, 8), (12, "8"), "12", 12]
)
def test_invalid_cuda_version_rejected(bad_cuda_version) -> None:
    with pytest.raises(ValueError, match="cuda_version"):
        gdn_prefill_supported_backends(
            device_capability=(9, 0),
            cuda_version=bad_cuda_version,
            check_runtime_availability=False,
        )
