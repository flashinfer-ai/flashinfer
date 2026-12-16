# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the FlashInfer project

"""CPU test: ``flashinfer.deep_gemm.hash_to_hex`` runs on a FIPS-enabled host.

``hashlib.md5()`` raises ``ValueError`` on such a host unless it is called with
``usedforsecurity=False``. The digest must not change, because it names a
prebuilt cubin.
"""

import hashlib

import pytest

import flashinfer.deep_gemm as dg

pytestmark = pytest.mark.cpu_only


def test_hash_to_hex_on_a_fips_host(monkeypatch):
    real_md5 = hashlib.md5

    def fips_md5(*args, usedforsecurity=True, **kwargs):
        if usedforsecurity:
            raise ValueError("[digital envelope routines] unsupported")
        return real_md5(*args, usedforsecurity=False, **kwargs)

    monkeypatch.setattr(dg.hashlib, "md5", fips_md5)
    expected = real_md5(b"x", usedforsecurity=False).hexdigest()[:12]
    assert dg.hash_to_hex("x") == expected
