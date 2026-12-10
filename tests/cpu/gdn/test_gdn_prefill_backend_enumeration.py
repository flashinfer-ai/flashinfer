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

import pytest
import torch

from flashinfer import gdn_prefill
from flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper import should_use_cp_host
from flashinfer.gdn_prefill import (
    GDNPrefillBackend,
    chunk_gated_delta_rule,
    gdn_prefill_supported_backends,
)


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
def test_runtime_unavailable_branches_for_cake_cudnn_and_cute_dsl(monkeypatch) -> None:
    monkeypatch.setattr(gdn_prefill, "is_cute_dsl_arch_supported", lambda *a, **k: True)
    monkeypatch.setattr(gdn_prefill, "chunk_gated_delta_rule_sm100", object())
    monkeypatch.setattr(gdn_prefill, "cp_delta_rule_dsl_sm100", object())
    monkeypatch.setattr(gdn_prefill, "_CAKE_GDN_AVAILABLE", True)
    monkeypatch.setattr(gdn_prefill, "_cake_gdn", object())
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
@pytest.mark.parametrize("bad_capability", [(9,), (9, 0, 0), (True, 0)])
def test_invalid_device_capability_rejected(bad_capability) -> None:
    with pytest.raises(ValueError, match="device_capability"):
        gdn_prefill_supported_backends(
            device_capability=bad_capability,
            check_runtime_availability=False,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad_cuda_version", [(12,), (12, 8, 1), (12, False)])
def test_invalid_cuda_version_rejected(bad_cuda_version) -> None:
    with pytest.raises(ValueError, match="cuda_version"):
        gdn_prefill_supported_backends(
            device_capability=(9, 0),
            cuda_version=bad_cuda_version,
            check_runtime_availability=False,
        )
