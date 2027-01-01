"""Exercise all three memory checks on the CPU lane."""

import os
import subprocess
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.infra.test_helpers import device_canary as dc

pytestmark = pytest.mark.cpu_only
Trip = dc.CanaryCorruptionError
_DTYPES = "bfloat16 float16 float32 float64 int8 uint8 int32 int64 float8_e4m3fn float8_e5m2 bool"


def _trip(fn, *args, match=None):
    with pytest.raises(Trip, match=match) as exc:
        fn(*args)
    return exc.value


def test_import_does_not_initialize_cuda():
    probe = 'import sys, torch; from tests.infra.test_helpers import device_canary; assert not torch.cuda.is_initialized() and not ({"flashinfer", "pytest"} & set(sys.modules))'
    subprocess.run([sys.executable, "-c", probe], check=True)


@pytest.fixture
def canary(monkeypatch):
    monkeypatch.setitem(sys.modules, "_perm", mod := ModuleType("_perm"))
    mod.cache = {}
    with dc.DeviceCanary("cpu") as c:
        c.register_asset(dc.AssetSpec("perm", "_perm", "cache"))
        yield c


@pytest.mark.parametrize("dtype", _DTYPES.split())
def test_red_zone_clean_pass_across_dtypes(canary, dtype):
    z = canary.guarded_tensor((3, 7), getattr(torch, dtype), fill_value=0)
    assert z.view.data_ptr() % 256 == 0
    z.poison_payload(lambda t: t.zero_())
    assert canary.verify().checked_red_zones == 1


def test_red_zone_layout_overruns_and_gaps(canary):
    for opt, val in (
        *[("align_bytes", n) for n in (0, -256, 3)],
        *[(k, -1) for k in ("guard_bytes", "min_guard_rows", "max_auto_guard_bytes")],
        *[("strides", s) for s in ((-8, 1), (1,), (8, 1, 1))],
    ):
        with pytest.raises(ValueError, match="strides" if opt == "strides" else None):
            canary.guarded_tensor((4, 8), torch.float32, **{opt: val})
    for strides in ((1, 4), (0, 1), (1, 1)):
        z = canary.guarded_tensor((4, 8), torch.float32, strides=strides)
        assert z._gaps is None
        z.verify()
    z = canary.guarded_tensor((0, 100000), torch.float32, guard_bytes=None)
    assert not z.view.numel() and len(z.before) == 65536
    z.after[0] = 0
    _trip(z.verify)
    for side, i in (("before", -1), ("after", 0)):
        z = canary.guarded_tensor((2, 3), torch.float16)
        getattr(z, side)[i] = 0
        f = _trip(z.verify).findings[0]
        assert (f.side, f.byte_offset, f.corrupted_bytes) == (side, i, 1)
    for dtype in (torch.bfloat16, torch.float32):
        z = canary.guarded_tensor((2, 4), dtype)
        z.after.view(dtype).add_(0.0)
        _trip(z.verify, match="after")
    z = canary.guarded_tensor((3, 5), torch.uint8, fill_value=7)
    for i in (0, 1, 42, -1):
        z.verify()
        z.after[i] = 0
        _trip(z.verify)
        z.reset_guards()
    assert z.view.sum() == 105
    z = canary.guarded_tensor((3, 256), torch.bfloat16, guard_bytes=1)
    z.view.as_strided((4, 256), (256, 1))[3].zero_()
    f = _trip(z.verify).findings[0]
    assert f.element_coords == (0, 0) and f.last_byte_offset == 511
    z = canary.guarded_tensor((4, 8), torch.float32, strides=(16, 1), fill_value=1)
    z.verify()
    z.view.as_strided((3, 16), (16, 1))[1, 10] = 0
    assert _trip(z.verify, match="stride_gap").findings[0].element_coords == (1, 10)
    z.reset_guards()
    z.verify()
    assert z.view.sum() == 32


def test_asset_snapshot_content_swaps_and_growth(canary, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", sync := Mock())
    cache = sys.modules["_perm"].cache
    for t, fn in (
        (torch.tensor([0, 2, 1]), lambda t: t.copy_(t.roll(1))),
        (torch.arange(23), lambda t: t[4:5].bitwise_xor_(1)),
        (torch.arange(512), lambda t: t[:2].add_(torch.tensor([1, -1]))),
        (torch.arange(512), lambda t: t.copy_(t.roll(256))),
    ):
        cache["k"] = t
        canary.snapshot_assets()
        fn(t)
        assert _trip(canary.verify).findings[0].name == "_perm.cache['k']"
    for row in (0, 511):
        t = cache["k"] = torch.zeros((row + 2, 256), dtype=torch.int64)
        t[row, 0] = t[row + 1, 1] = 1
        canary.snapshot_assets()
        t[row:] = t[row:].flip(0)
        _trip(canary.verify, match="asset_snapshot")
    cache.clear()
    canary.register_asset(dc.AssetSpec("absent", "_unloaded", "cache"))
    cache["cycle"] = cache
    count = canary.snapshot_assets()
    assert "_unloaded" not in sys.modules
    cache["k"] = [t := torch.arange(14, dtype=torch.uint8)[1:]]
    assert canary.verify().checked_assets == count + 1
    t[-1] = 0
    _trip(canary.verify)
    for val in (t.view(1, -1), t.clone()):
        cache["k"] = [val]
        canary.verify()
    cache.clear()
    assert canary.verify().checked_assets == count
    sync.assert_not_called()
    gpu, registry = torch.device("cuda:0"), canary._assets
    cache["k"] = Mock(spec=torch.Tensor, device=gpu, is_cuda=True)
    monkeypatch.setattr(registry, "_tensor_digest", lambda _: torch.arange(3))
    for _ in range(2):
        assert registry.verify(gpu) == 1
        sync.assert_called_once_with(gpu)


@pytest.mark.parametrize("rev", [False, True])
def test_asset_snapshot_shared_container_depth(canary, rev):
    a = []
    a.append([a])
    t, u = torch.arange(4), torch.arange(4, 8)
    s = [t, [u]]
    pairs = [("deep", [[[s]]]), ("mid", [[s]]), ("shallow", s)]
    sys.modules["_perm"].cache.update(pairs[::-1] if rev else pairs, mutual=a)
    assert canary.snapshot_assets() == 2
    for x in (t, u):
        x[0] ^= 1
        _trip(canary.verify)
        x[0] ^= 1
    assert canary.verify().checked_assets == 2


def test_asset_snapshot_metadata_mutation(canary):
    for shape, mutate in (
        ((2, 3), lambda t: (t.zero_(), t.transpose_(0, 1))),
        ((4, 4), lambda t: t.transpose_(0, 1)),
        ((8,), lambda t: t.resize_(1024)),
        ((8,), lambda t: t.resize_(0)),
        ((8,), lambda t: t.set_()),
        ((4,), lambda t: t.as_strided_((4,), (0,))),
    ):
        t = sys.modules["_perm"].cache["k"] = torch.ones(shape)
        canary.snapshot_assets()
        mutate(t)
        for _ in range(2):
            _trip(canary.verify, match="metadata changed")


def test_scattered_canaries_lifecycle_and_determinism(canary, monkeypatch):
    for kind in (dc.ScatteredCanaryPool, dc.DeviceCanary):
        for opt in ("density", "budget_mb"):
            for val in (-1, float("inf"), float("nan")):
                with pytest.raises(ValueError, match=opt):
                    kind().arm(device="cpu", **{opt: val})
    assert not canary.armed
    canary.arm(budget_mb=0.5)
    assert canary.armed and canary.verify().checked_canaries
    slots = canary._scattered._canaries
    for pool in (canary, canary._scattered):
        pytest.raises(ValueError, pool.arm, 1e308, budget_mb=50)
        assert canary.armed and canary._scattered._canaries is slots
    canary._scattered._canaries[0][7] = 0
    f = (exc := _trip(canary.verify, "phase")).findings[0]
    assert (exc.tag, f.name, f.byte_offset) == ("phase", "canary[0]", 14)
    canary.disarm()
    assert not canary.armed and not canary._scattered._canaries
    sizes = lambda: (
        canary.arm(1, budget_mb=50, seed=1234),
        [t.nbytes for t in canary._scattered._canaries],
    )[1]
    a = sizes()
    assert a == sizes() and 350 <= len(a) <= 400 and min(a) <= 2**20 < max(a)
    assert 48 << 20 <= sum(a) <= 50 << 20
    for kw in ({"density": 0}, {"budget_mb": 0}):
        canary.arm(**kw)
        assert canary.armed and canary.verify().checked_canaries == 0
    monkeypatch.setattr(canary, "snapshot_assets", Mock(side_effect=RuntimeError("x")))
    pytest.raises(RuntimeError, canary.arm, budget_mb=0.5).match("x")
    assert not (canary.armed or canary._scattered._canaries)
    assert canary.device == torch.device("cpu")


def test_capture_and_snapshot_sync_ordering(canary, monkeypatch):
    canary.guarded_tensor((2,), torch.int32).before[-1] = 0
    cap, sync = Mock(return_value=True), Mock()
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    with monkeypatch.context() as m:
        m.setattr(canary, "device", "cuda:0")
        m.setattr(torch.cuda, "is_initialized", lambda: True)
        m.setattr(torch.cuda, "is_current_stream_capturing", cap)
        m.setattr(torch.cuda, "synchronize", sync)
        m.setattr(canary._assets, "verify", lambda *_: pytest.fail("capture digest"))
        report = canary.verify(clear_red_zones=True)
        assert report.skipped_reason == "cuda_graph_capture" and canary._zones
        cap.assert_called_once_with()
        assert canary.snapshot_assets() == 0
        canary.arm(budget_mb=0.5)
        assert not canary.armed and cap.call_count == 3 and not sync.called
    _trip(lambda: canary.verify(clear_red_zones=True))
    assert not canary._zones
    canary.guarded_tensor((1,), torch.int8)
    t = sys.modules["_perm"].cache["k"] = torch.zeros(8, dtype=torch.int64)
    ev, orig, cpu = [], canary._assets.verify, torch.device("cpu")
    sync = Mock(side_effect=lambda d: (ev.append(("s", d)), t.fill_(7)))
    chk = lambda d, g="": (ev.append(("v", d, int(t[0]))), orig(cpu, g))[1]
    monkeypatch.setattr(canary, "device", "cuda")
    monkeypatch.setattr(canary._assets, "verify", Mock(side_effect=chk))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: sync.called)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert canary.snapshot_assets() == 1
    canary.verify("lazy", run_health_probe=False)
    c2 = torch.device("cuda:2")
    canary._assets.verify.assert_called_with(c2, "lazy")
    assert ev == [("s", torch.device("cuda")), ("v", c2, 7), ("s", c2), ("v", c2, 7)]
    sync.side_effect = RuntimeError("CUDA sync")
    pytest.raises(RuntimeError, canary.verify, clear_red_zones=True).match("CUDA sync")
    assert not canary._zones


def test_env_singleton_specs_and_plugin_hooks(monkeypatch):
    assert issubclass(Trip, RuntimeError) and not issubclass(Trip, AssertionError)
    m = monkeypatch
    m.delenv("FLASHINFER_DEVICE_CANARY", raising=False)
    assert dc.canary_enabled_from_env()
    for raw in ("", " 0 ", "FaLse", " NO", "Off "):
        m.setenv("FLASHINFER_DEVICE_CANARY", raw)
        assert not dc.canary_enabled_from_env()
    m.setenv("FLASHINFER_DEVICE_CANARY_DENSITY", "0")
    m.setattr(dc, "_default", dc.DeviceCanary("cpu"))
    with dc.get_default_canary() as c:
        dc.arm(device="cpu")
        with c.bracket_phase("clean"):
            dc.guarded_tensor((4,), torch.int8)
        r = dc.verify()
        assert c.armed and r.checked_canaries == 0 and r.checked_red_zones == 1
    assert not c._zones and not c.armed
    m.delitem(sys.modules, name := "flashinfer.fused_moe.prepare", raising=False)
    m.setattr(torch.cuda, "synchronize", sync := Mock(side_effect=AssertionError))
    m.setattr(torch.cuda, "is_initialized", lambda: False)
    attrs = {s.attr_name for s in c._assets.specs}
    bad = {"_SCALED_OUTPUT_FACTOR_CACHE", "_ALPHA_ONE_CACHE"}
    assert "_SCALAR_CACHE" in attrs and not (bad & attrs)
    c.snapshot_assets()
    dc.DeviceCanary().snapshot_assets()
    assert name not in sys.modules and not sync.called
    plugins, opts = [], {"device_canary": True, "device_canary_density": 0.0}
    pm = SimpleNamespace(register=plugins.append)
    m.setenv("FLASHINFER_DEVICE_CANARY", "1")
    m.setattr(torch.cuda, "is_available", lambda: True)
    dc.pytest_configure(SimpleNamespace(getoption=opts.get, pluginmanager=pm))
    pl, item = plugins[0], Mock(nodeid="t", get_closest_marker=lambda _: None)
    c.arm = Mock(wraps=c.arm)
    list(pl.pytest_runtest_setup(item))
    list(pl.pytest_runtest_setup(item))
    assert c.armed and c.arm.call_count == 1
    c.disarm()
    list(pl.pytest_runtest_setup(item))
    assert c.armed and c.arm.call_count == 2
    m.setattr(dc, "_default", c2 := dc.DeviceCanary("cpu"))
    list(pl.pytest_runtest_setup(item))
    assert c2.armed
    c2.guarded_tensor((1,), torch.int8).after[0] = 0
    next(gen := pl.pytest_runtest_teardown(item, None))
    pytest.raises(RuntimeError, gen.throw, RuntimeError("td")).match("td")
    wrapped = pytest.skip.Exception()
    wrapped.__cause__ = wrapped
    assert not dc._is_cuda_fatal(wrapped)
    wrapped.__context__ = oom = torch.OutOfMemoryError()
    assert dc._is_cuda_fatal(wrapped)
    fatal = (oom, RuntimeError("CUDA error"), wrapped, _trip(c2.verify))
    other = (ValueError(), pytest.skip.Exception(), RuntimeError("unrelated"))
    for hook in (pl.pytest_runtest_setup, pl.pytest_runtest_call):
        for exc in fatal + other:
            c2.verify, gen = Mock(), hook(item)
            next(gen)
            pytest.raises(type(exc), gen.throw, exc)
            assert (pl._tripped == item.nodeid) == (exc in fatal)
            list(pl.pytest_runtest_teardown(item, None))
            assert c2.verify.called == (exc in other)
            item.nodeid += "x"
            list(pl.pytest_runtest_setup(item))
            assert pl._tripped is None
    pl.pytest_sessionfinish()
    assert not c2.armed


def test_pytest_plugin_whole_file_bracketing(tmp_path):
    path = tmp_path / "test_plugin.py"
    path.write_text("""import pytest, torch
from tests.infra.test_helpers import device_canary as dc
c = dc.get_default_canary(); c._initial_device = c.device = "cpu"
torch.cuda.is_available = lambda: True
@pytest.fixture(scope="session", autouse=True)
def fin(): yield; c._scattered._canaries[0][0] = 0
@pytest.fixture(scope="module")
def keep(): dc.guarded_tensor((1,), torch.int8, name="fixture")
@pytest.mark.cpu_only
def test_cpu(): assert not torch.cuda.is_initialized() and not dc.verify().checked_canaries
def test_clean(keep): dc.guarded_tensor((1,), torch.int8, name="tmp"); assert dc.verify().checked_red_zones == 2 and dc.verify().checked_canaries
def test_skip(keep): dc.guarded_tensor((1,), torch.int8).after[0] = 0; pytest.skip("original")
def test_xfail(keep): dc.guarded_tensor((1,), torch.int8).after[0] = 0; pytest.xfail("original")
def test_original(keep): dc.guarded_tensor((1,), torch.int8).after[0] = 0; raise ValueError("original error")
def test_trip(keep): dc.guarded_tensor((1,), torch.int8, name="writer").after[0] = 0
def test_after_trip(keep): assert [z.name for z in c._zones] == ["fixture"] and dc.verify().checked_canaries
def test_clear_inside(): c.clear_red_zones(); dc.guarded_tensor((1,), torch.int8).after[0] = 0; pytest.skip("x")
def test_after_clear(): assert not c._zones and dc.verify().checked_canaries
def test_disarm(): dc.disarm(); assert not c.armed
def test_rearmed(): assert c.armed and dc.verify().checked_canaries
def test_ctx_disarm():
    with dc.get_default_canary(): pass
    assert not c.armed
def test_after_ctx(): assert c.armed and dc.verify().checked_canaries
""")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", dc.__name__, "--device-canary"]
    cmd += ["-o", "markers=cpu_only", "--device-canary-budget-mb=0.5"]
    cmd += ["--device-canary-density=1", "-o", f"cache_dir={tmp_path}/cache", str(path)]
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    env["FLASHINFER_DEVICE_CANARY"] = "1"
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = res.stdout + res.stderr
    assert res.returncode == 1 and "test_trip [red_zone] writer" in out, out
    assert "ValueError: original error" in out
    assert "[teardown] [scattered_canary]" in out
    assert "INTERNALERROR" not in out
    assert "2 failed, 8 passed, 2 skipped, 1 xfailed, 1 error" in out, out
