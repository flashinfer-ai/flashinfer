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

import pytest

from flashinfer.jit import _cute_dsl_source as sa

pytestmark = pytest.mark.cpu_only


def test_initializer_digest_cache_hit_and_invalidation(tmp_path):
    init_py = tmp_path / "__init__.py"
    init_py.write_text("from .a import x\nfrom .b import y\n")
    sa._initializer_digest_cached.cache_clear()
    d1 = sa._initializer_digest(init_py, {"x"})
    assert sa._initializer_digest(init_py, {"x"}) == d1
    assert sa._initializer_digest_cached.cache_info().hits == 1
    assert sa._initializer_digest(init_py, {"x", "y"}) != d1
    init_py.write_text("from .a import x\nZ = 1\n")
    assert sa._initializer_digest(init_py, {"x"}) != d1
    assert sa._initializer_digest_cached.cache_info().misses == 3


def test_hash_source_files_fast_path_and_invalidation(tmp_path, monkeypatch):
    pkg = tmp_path / "flashinfer"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .helper import val\nfrom .unused import u\n")
    (pkg / "helper.py").write_text("val = 1\n")
    (pkg / "unused.py").write_text("u = 0\n")
    (pkg / "version.py").write_text("__version__ = '0'\n")
    kernel = pkg / "kernel.py"
    kernel.write_text("from flashinfer.helper import val\n")
    link = tmp_path / "kernel_link.py"
    link.symlink_to(kernel)

    monkeypatch.setattr(sa, "_PACKAGE_DIR", pkg.resolve())
    monkeypatch.setenv("FLASHINFER_CUTE_DSL_STRICT_CACHE_KEY", "1")
    sa._import_closure.cache_clear()

    version_kernel = pkg / "version_kernel.py"
    version_kernel.write_text("from flashinfer.version import __version__\n")

    k = str(kernel.resolve())
    vk = str(version_kernel.resolve())
    h_single = sa._hash_source_files((k,))
    assert h_single == sa._hash_source_files((k, k))
    h_link = sa._hash_source_files((str(link),))
    assert h_link != ""
    assert h_link == sa._hash_source_files((str(link), k))
    assert sa._hash_source_files((str((pkg / "version.py").resolve()),)) != h_single

    h_version_kernel = sa._hash_source_files((vk,))
    (pkg / "version.py").write_text("__version__ = '1'\n")
    assert sa._hash_source_files((vk,)) == h_version_kernel

    (pkg / "helper.py").write_text("val = 2\n")
    h_helper = sa._hash_source_files((k,))
    assert h_helper != h_single
    assert sa._hash_source_files((str(link),)) != h_link
    (pkg / "__init__.py").write_text("from .helper import val\nX = 1\n")
    assert sa._hash_source_files((k,)) != h_helper
