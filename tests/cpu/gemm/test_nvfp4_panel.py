"""SM12x NVFP4 scheduling decisions need only shape and L2 capacity."""

from types import SimpleNamespace

import pytest
import torch

from flashinfer.gemm import gemm_base
from flashinfer.gemm.gemm_base import _sm12x_nvfp4_group_m


@pytest.mark.parametrize("tile_m", [64, 128])
def test_nvfp4_panel_size(tile_m):
    mib = 1024**2

    def rows(m, n, k, l2_mib):
        group = _sm12x_nvfp4_group_m(m, n, k, tile_m, l2_mib * mib)
        return tile_m * group if group > 1 else 0

    # A and its scales occupy 54 MiB. Keep the default on larger caches.
    assert rows(8192, 4096, 12288, 24) == 2048
    assert rows(8192, 4096, 12288, 128) == 0
    assert rows(12288, 4096, 16384, 128) == 0
    assert rows(16384, 4096, 12288, 128) == 0
    # With 128 MiB, a tall A alone is not enough. B must reach 112 MiB too.
    assert rows(24576, 4096, 12288, 128) == 0
    assert rows(24576, 16384, 12288, 128) == 0
    assert rows(24576, 17792, 12288, 128) == 4096
    assert rows(20480, 12288, 28672, 128) == 4096
    assert rows(8192, 4096, 16384, 24) == 1024

    # Just above the GB10 panel limits, use the next smaller group.
    assert rows(6144, 6144, 7200, 24) == 2048
    assert rows(8192, 4096, 14400, 24) == 1024

    # At K=4096, 8192 rows occupy 18 MiB. Keep the N walk for a small B.
    assert rows(8192, 4096, 4096, 24) == 0
    assert rows(24576, 4096, 4096, 24) == 0
    assert rows(8192, 8192, 4096, 24) == 4096
    assert rows(4096, 4096, 12288, 24) == 2048
    assert rows(4096, 4096, 4096, 24) == 0
    assert rows(8192, 2048, 12288, 24) == 0
    assert rows(8191, 4096, 12288, 24) == 0


@pytest.mark.parametrize("tile_m", [64, 128])
@pytest.mark.parametrize("l2_mib", [0, 32, 48, 64, 96, 192])
def test_nvfp4_panel_unvalidated_l2(tile_m, l2_mib):
    # Even when packed A exceeds L2, keep the original order on untested GPUs.
    for m in (8192, 16384, 32768):
        assert _sm12x_nvfp4_group_m(m, 4096, 12288, tile_m, l2_mib * 1024**2) == 1


@pytest.mark.parametrize(
    "m,n,l2_mib,group_m,along_m",
    [
        (4096, 8192, 24, 32, False),  # Grouping overrides the M walk.
        (4097, 8192, 24, 1, True),  # Tail retains the ordinary M walk.
        (4097, 4096, 24, 1, False),  # Tail retains the ordinary N walk.
        (4096, 8192, 0, 1, True),
        (4096, 4096, 0, 1, False),
    ],
)
def test_nvfp4_panel_raster_key(monkeypatch, m, n, l2_mib, group_m, along_m):
    pytest.importorskip("cutlass")
    props = SimpleNamespace(L2_cache_size=l2_mib * 1024**2)
    monkeypatch.setattr(gemm_base, "get_device_properties", lambda device: props)
    monkeypatch.setattr(gemm_base, "get_device_index", lambda device: 0)
    calls = []

    def fake_compile(cache, key, make_kernel, **kwargs):
        calls.append((key, make_kernel(), kwargs))
        return (lambda *args: None), 48

    monkeypatch.setattr(gemm_base, "_compile_block_scaled_gemm", fake_compile)
    k = 12288
    a = torch.empty(m, k // 2, dtype=torch.uint8)
    b = torch.empty(n, k // 2, dtype=torch.uint8)
    sa = torch.empty((m + 127) // 128 * 128, k // 16, dtype=torch.uint8)
    sb = torch.empty(n, k // 16, dtype=torch.uint8)
    out = torch.empty(m, n, dtype=torch.bfloat16)
    inputs = [a, b.T, sa, sb.T, None, out.dtype, out, 16, True, None]
    runner = gemm_base._b12x_gemm_fp4_runner(12, 1, False, out.dtype, True)
    runner.forward(inputs, tactic=((64, 128), (1, 1), False, True, "sm120", None))
    ((key, kernel, kwargs),) = calls
    assert key[2] == (1, 1)
    assert key[-2:] == (group_m, along_m)
    assert kernel.group_m == group_m
    assert kernel.raster_along_m is along_m
    name = kwargs["disk_kernel_name_fn"](key, 1, 48)
    assert f"_gm{group_m}_rm{int(along_m)}_" in name
