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

import pytest

from flashinfer import locality_domain as ld


@pytest.fixture
def supported(monkeypatch):
    monkeypatch.setattr(ld, "_dsl_cuda_version", lambda: (13, 5))
    monkeypatch.setattr(ld, "_driver_version", lambda: 13050)
    monkeypatch.setattr(ld, "_domain_count", lambda _: 2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("version", [(0, 0), (13, 4)])
def test_locality_domain_id_rejects_old_or_missing_dsl(monkeypatch, version):
    monkeypatch.setattr(ld, "_dsl_cuda_version", lambda: version)
    assert "CUTLASS DSL built with CUDA 13.5" in (
        ld.locality_domain_id_unsupported_reason(0)
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("version", [0, 13040])
def test_locality_domain_id_rejects_old_or_unknown_driver(
    supported, monkeypatch, version
):
    monkeypatch.setattr(ld, "_driver_version", lambda: version)
    assert "cuDriverGetVersion >= 13050" in (
        ld.locality_domain_id_unsupported_reason(0)
    )


@pytest.mark.cpu_only
def test_locality_domain_id_rejects_single_domain(supported, monkeypatch):
    monkeypatch.setattr(ld, "_domain_count", lambda _: 1)
    assert "at least two locality domains" in (
        ld.locality_domain_id_unsupported_reason(0)
    )


@pytest.mark.cpu_only
def test_locality_domain_id_reports_unknown_domain_count(supported, monkeypatch):
    monkeypatch.setattr(ld, "_domain_count", lambda _: None)
    assert "cannot query the CUDA locality-domain count" in (
        ld.locality_domain_id_unsupported_reason(0)
    )


@pytest.mark.cpu_only
def test_locality_domain_id_rejects_non_cuda_device(supported):
    assert "require a CUDA device" in ld.locality_domain_id_unsupported_reason("cpu")


@pytest.mark.cpu_only
def test_locality_domain_id_accepts_supported_environment(supported, monkeypatch):
    queried = []
    monkeypatch.setattr(ld, "_domain_count", lambda i: queried.append(i) or 2)
    assert ld.locality_domain_id_unsupported_reason("cuda:3") is None
    assert queried == [3]


@pytest.mark.cpu_only
def test_driver_version_reads_the_driver(monkeypatch):
    class _Fake:
        def out(self, name, ctype, *args):
            assert name == "cuDriverGetVersion" and not args
            return 13050

    monkeypatch.setattr(ld, "_driver", lambda: _Fake())
    assert ld._driver_version.__wrapped__() == 13050

    def no_driver():
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(ld, "_driver", no_driver)
    assert ld._driver_version.__wrapped__() == 0


@pytest.mark.cpu_only
def test_device_reader_rejects_old_dsl_while_tracing(monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.locality_domain_device import locality_domain_id

    monkeypatch.setattr(ld, "_dsl_cuda_version", lambda: (13, 4))
    with pytest.raises(RuntimeError, match="CUTLASS DSL built with CUDA 13.5"):
        locality_domain_id()
