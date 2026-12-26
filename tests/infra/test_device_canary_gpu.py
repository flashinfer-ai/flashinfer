"""Single-GPU checks for the #3957 silent write and allocator coverage."""

import gc
import statistics
import sys
from types import ModuleType

import pytest
import torch

from tests.infra.test_helpers import device_canary as dc

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

triton = None
if torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl
    except ImportError:
        triton = None

if triton is not None:

    @triton.jit
    def _epilogue(x, out, zero, overrun: tl.constexpr):
        row, col = tl.program_id(0), tl.arange(0, 256)
        tl.store(out + row * 256 + col, tl.load(x + row * 256 + col))
        if overrun and row == 0:
            # One writer per lane. A runtime addend also works without BF16 atomics.
            tail = out + 4 * 256 + col
            tl.store(tail, tl.load(tail).to(tl.float32) + zero)


def _cuda_dtype():
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float32


@pytest.mark.skipif(triton is None, reason="requires Triton")
def test_one_row_overrun():
    c = dc.DeviceCanary("cuda")
    x = torch.randn((4, 256), dtype=_cuda_dtype(), device="cuda")
    z = c.guarded_tensor(x.shape, x.dtype, name="moe_out")
    for overrun in (False, True):
        _epilogue[(4,)](x, z.view, 0.0, overrun)
        assert torch.equal(x, z.view)
        if not overrun:
            c.verify("clean")
    with pytest.raises(dc.CanaryCorruptionError, match="moe_out after"):
        c.verify("overrun")


def test_permute_cache(monkeypatch):
    # All ones is already a quiet NaN. Repeat 0xFFA5 for signaling BF16 and FP32.
    perm = torch.empty(4096, dtype=torch.int64, device="cuda")
    perm.view(torch.int16).fill_(dc.REDZONE_SENTINEL_I16)
    c = dc.DeviceCanary("cuda")
    mod = ModuleType("_fake_permute")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    mod.cache = {"k": perm}
    c.register_asset(dc.AssetSpec("perm", mod.__name__, "cache"))
    c.snapshot_assets()
    c.verify()
    perm.view(_cuda_dtype())[16:32].add_(0.0)
    with pytest.raises(dc.CanaryCorruptionError, match="_fake_permute"):
        c.verify()


def test_side_stream_asset_snapshot(monkeypatch):
    with dc.DeviceCanary("cuda") as c:
        mod = ModuleType("_side_stream")
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        mod.cache = {}
        c.register_asset(dc.AssetSpec("side", mod.__name__, "cache"))
        buf = torch.zeros(1 << 20, dtype=torch.int64, device="cuda")
        torch.cuda.synchronize()
        base = c.snapshot_assets()
        with torch.cuda.stream(torch.cuda.Stream()):
            buf.fill_(7)
        mod.cache["side_stream"] = buf
        assert c.snapshot_assets() == base + 1
        c.verify("side_stream")
        buf[0] = 0
        pytest.raises(dc.CanaryCorruptionError, c.verify, "side_stream")


@pytest.mark.parametrize("density", [0.25, 0.5, 1.0, 2.0])
def test_scattered_pool(density):
    gc.collect()
    if torch.cuda.mem_get_info()[0] < (1000 * density) * (1 << 20):
        pytest.skip("Insufficient free memory for this density under the 5% cap")
    before = torch.cuda.memory_allocated()
    with dc.DeviceCanary("cuda") as c:
        c.arm(density, budget_mb=50, seed=1234)
        retained = (torch.cuda.memory_allocated() - before) / (1 << 20)
        assert 50 * density - 2 <= retained <= 50 * density + 1
        count = c.verify("warmup").checked_canaries
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples, wall = [], []
        for _ in range(50):
            start.record()
            wall.append(c.verify("timed").elapsed_ms)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        median = statistics.median(samples)
        assert len(samples) == 50 and median > 0
        print(
            f"{torch.cuda.get_device_name()} {density=} {count=} {retained=:.2f} MiB, median={median:.3f} ms, "
            f"p95={sorted(samples)[47]:.3f} ms, wall_ms={statistics.median(wall):.3f}"
        )
        c._scattered._canaries[count // 2].view(_cuda_dtype())[:16].add_(0.0)
        with pytest.raises(dc.CanaryCorruptionError, match="scattered_canary"):
            c.verify("damaged")
    gc.collect()
    assert abs(torch.cuda.memory_allocated() - before) < 1 << 20


def test_capture_and_replay():
    with dc.DeviceCanary("cuda") as c:
        c.arm(1, budget_mb=50, seed=1234)
        x = torch.ones(1024, device="cuda")
        out = torch.empty_like(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out.copy_(x * 2)
            assert c.verify().skipped_reason == "cuda_graph_capture"
        x.fill_(3)
        graph.replay()
        assert c.verify().checked_canaries
        assert torch.equal(out, x * 2)
