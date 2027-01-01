"""Single-device memory checks for fuzzers. Opt in elsewhere with
pytest -p tests.infra.test_helpers.device_canary --device-canary.
"""

import math
import os
import random
import sys
import time
import warnings
import weakref
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, fields, is_dataclass

import torch

# Repeated pairs are signaling NaNs in both BF16 and FP32. Even += 0 trips.
REDZONE_SENTINEL_I16 = -91
DEFAULT_SEED = 3978
_ENV = "FLASHINFER_DEVICE_CANARY"


@dataclass(frozen=True)
class CorruptionFinding:
    mechanism: str
    name: str
    data_ptr: int
    summary: str
    side: str = ""
    byte_offset: int | None = None
    last_byte_offset: int | None = None
    corrupted_bytes: int = 0
    element_coords: tuple[int, ...] | None = None
    expected_hex: str = ""
    actual_hex: str = ""


class CanaryCorruptionError(RuntimeError):
    """Must escape FuzzLedger's tolerated AssertionError handler."""

    def __init__(self, tag, finding):
        self.tag, self.mechanism, self.findings = tag, finding.mechanism, (finding,)
        super().__init__(f"{tag} [{self.mechanism}] {finding.name} {finding.summary}")


@dataclass(frozen=True)
class VerifyReport:
    tag: str
    checked_red_zones: int = 0
    checked_assets: int = 0
    checked_canaries: int = 0
    skipped_reason: str | None = None
    elapsed_ms: float = 0.0


def _damage(tag, name, data, expected, side="", zone=None):
    actual = data.cpu().view(torch.uint8)
    bad = (actual != expected).nonzero().flatten()
    i = int(bad[0])
    first, last = i, int(bad[-1])
    coords, ptr = None, data.data_ptr()
    if zone is not None:
        view = zone.view
        width = view.size(-1) if view.ndim else 1
        if side == "stride_gap":
            first, last = zone._gaps[[first, last]].tolist()
            ptr = view.data_ptr()
            width = view.stride(-2) if view.ndim >= 2 else 1
        elif side == "before":
            first, last = first - len(data), last - len(data)
        if view.ndim >= 2:
            coords = divmod(first // view.element_size(), max(1, width))
    want, got = (bytes(t[i : i + 8].tolist()).hex() for t in (expected, actual))
    summary = f"{side} bytes {first}..{last} ({len(bad)} changed), coords={coords}, expected {want}, got {got}"
    if not side:
        summary += ". Verify after each runner/tactic to isolate the writer."
    kind = "red_zone" if side else "scattered_canary"
    finding = CorruptionFinding(
        kind, name, ptr, summary, side, first, last, len(bad), coords, want, got
    )
    raise CanaryCorruptionError(tag, finding)


class RedZoneBuffer:
    def __init__(
        self,
        shape,
        dtype,
        *,
        device=None,
        name="output",
        strides=None,
        align_bytes=256,
        guard_bytes=4096,
        min_guard_rows=1,
        max_auto_guard_bytes=65536,
        fill_value=None,
    ):
        self.name = name
        if align_bytes <= 0 or align_bytes & (align_bytes - 1):
            raise ValueError("align_bytes must be a positive power of two")
        guard_bytes = 0 if guard_bytes is None else guard_bytes
        if not (guard_bytes >= 0 and min_guard_rows >= 0 and max_auto_guard_bytes >= 0):
            raise ValueError("guard sizes must be nonnegative")
        if strides is None:
            layout = torch.empty(shape, device="meta", dtype=dtype)
        else:
            if len(strides) != len(shape) or any(s < 0 for s in strides):
                raise ValueError("strides must be nonnegative and match the shape rank")
            layout = torch.empty_strided(shape, strides, device="meta", dtype=dtype)
        size, span = layout.element_size(), layout.untyped_storage().nbytes()
        row = (shape[-1] if shape else 1) * size
        align = math.lcm(align_bytes, size, 2)
        guard = max(guard_bytes, min(min_guard_rows * row, max_auto_guard_bytes), 1)
        guard = (guard + align - 1) // align * align
        odd = span % 2
        total = 2 * guard + span + odd + align
        self.backing = torch.empty(total, dtype=torch.uint8, device=_device(device))
        start = (-self.backing.data_ptr()) % align + guard
        end = start + span
        self.before = self.backing[start - guard : start]
        self.after = self.backing[end : end + odd + guard]
        self._payload = self.backing[start:end]
        self.view = self._payload.view(dtype).as_strided(shape, layout.stride())
        self.backing.view(torch.int16).fill_(REDZONE_SENTINEL_I16)
        self._gaps = None
        if not layout.is_contiguous():
            mask = torch.ones(span // size, dtype=torch.bool, device="cpu")
            mask.as_strided(shape, strides).fill_(False)
            gaps = mask.repeat_interleave(size).nonzero().flatten()
            if gaps.numel():
                self._gaps = gaps.to(self.view.device)
                self._gap_bytes = self._payload.index_select(0, self._gaps)
        if odd:
            self.after[0] = 0xA5
        if fill_value is not None:
            self.fill_payload(fill_value)

    def fill_payload(self, value):
        self.view.fill_(value)

    def poison_payload(self, fn):
        fn(self.view)

    def reset_guards(self):
        self.before.view(torch.int16).fill_(REDZONE_SENTINEL_I16)
        self.after[len(self.after) % 2 :].view(torch.int16).fill_(REDZONE_SENTINEL_I16)
        if len(self.after) % 2:
            self.after[0] = 0xA5
        if self._gaps is not None:
            self._payload[self._gaps] = self._gap_bytes

    def verify(self, tag=""):
        for side, data in (("before", self.before), ("after", self.after)):
            odd = len(data) % 2
            lo, hi = torch.aminmax(data[odd:].view(torch.int16))
            ok = (lo == REDZONE_SENTINEL_I16) & (hi == REDZONE_SENTINEL_I16)
            if odd:
                ok &= data[0] == 0xA5
            if not ok:
                want = torch.full((len(data),), 0xA5, dtype=torch.uint8, device="cpu")
                want[odd + 1 :: 2] = 0xFF
                _damage(tag, self.name, data, want, side, self)
        if self._gaps is not None:
            gaps = self._payload.index_select(0, self._gaps)
            if not torch.equal(gaps, self._gap_bytes):
                _damage(tag, self.name, gaps, self._gap_bytes.cpu(), "stride_gap", self)


@dataclass(frozen=True)
class AssetSpec:
    name: str
    module_name: str
    attr_name: str
    recursive: bool = True


_CACHES = (
    ("fused_moe.prepare", "_TRTLLM_PERMUTE_CACHE"),
    ("fused_moe.prepare", "_TRTLLM_FP8_PERMUTE_CACHE"),
    ("fused_moe.prepare", "_TRTLLM_FP8_PER_TENSOR_PERMUTE_CACHE"),
    ("fused_moe.prepare", "_TRTLLM_MXINT4_PERMUTE_CACHE"),
    ("gemm.gemm_mm_fp4_cute_dsl", "_CUTE_DSL_ALPHA_ONE_CACHE"),
    ("prims_ts.gemm.api", "_SCALAR_CACHE"),
    ("batch_invariant.const_tensor", "_CACHE"),
)


def _walk(obj, path, seen, depth):
    if depth < 0 or seen.get(id(obj), -1) >= depth:
        return
    if isinstance(obj, torch.Tensor):
        seen[id(obj)] = math.inf
        yield path, obj
        return
    seen[id(obj)] = depth
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (tuple, list)):
        items = enumerate(obj)
    elif is_dataclass(obj) and not isinstance(obj, type):
        items = ((f.name, getattr(obj, f.name)) for f in fields(obj))
    else:
        return
    for key, child in items:
        yield from _walk(child, f"{path}[{key!r}]", seen, depth - 1)


class AssetRegistry:
    """Baselines new or replaced tensors on first sight; later checks verify them."""

    def __init__(self):
        self.specs = [AssetSpec(key, "flashinfer." + mod, key) for mod, key in _CACHES]
        self.clear()

    def clear(self):
        self._baseline = {}

    def _tensor_digest(self, tensor):
        c1, c2, c3 = 0x517CC1B727220A95, 0x2545F4914F6CDD1D, 0x3243F6A8885A308D
        sums = tensor.new_zeros(3, dtype=torch.int64)
        flat, size = tensor.reshape(-1), tensor.element_size()
        chunk = (1 << 18) // size
        for start in range(0, len(flat), chunk):
            part = flat[start : start + chunk]
            if part.stride(0) != 1 or part.data_ptr() % 8:
                part = part.clone(memory_format=torch.contiguous_format)
            raw = part.view(torch.uint8)
            if len(raw) % 8:
                raw = torch.nn.functional.pad(raw, (0, -len(raw) % 8))
            block = raw.view(torch.int64)
            # Mix global word positions before reduction so permutations don't cancel.
            pos = torch.arange(len(block), device=tensor.device) + start * size // 8
            h = (block ^ (pos * c1)) * c2
            h = (h ^ (h >> 33)) * c3
            sums[0] += h.sum()
            sums[1] += ((h ^ (h >> 29)) * c2).sum()
            sums[2] += (h * ((pos ^ c3) | 1)).sum()
        return sums

    def verify(self, device, tag=""):
        live, checks, new_cuda = {}, [], False
        for spec in self.specs:
            mod = sys.modules.get(spec.module_name)
            root = vars(mod).get(spec.attr_name) if mod is not None else None
            path = f"{spec.module_name}.{spec.attr_name}"
            for key, t in _walk(root, path, {}, 4 if spec.recursive else 0):
                old = self._baseline.get(key)
                same = bool(old and old[0]() is t)
                if not same and (t.device != device or not t.numel()):
                    continue
                meta = (t.data_ptr(), t.device, t.nbytes, t.shape, t.stride())
                meta += (t.storage_offset(), t.dtype)
                if same:
                    if old[1] != meta:
                        msg = f"metadata changed: {old[1]} -> {meta}"
                        f = CorruptionFinding("asset_snapshot", key, meta[0], msg)
                        raise CanaryCorruptionError(tag, f)
                    checks.append((key, old[2], self._tensor_digest(t)))
                    live[key] = old
                else:
                    live[key] = (weakref.ref(t), meta, self._tensor_digest(t))
                    new_cuda |= t.is_cuda
        if checks:
            keys, before, after = zip(*checks, strict=True)
            a, b = torch.stack(before), torch.stack(after)
            if not torch.equal(a, b):
                key = keys[int((a != b).any(1).nonzero()[0])]
                ptr = live[key][1][0]
                f = CorruptionFinding("asset_snapshot", key, ptr, "digest changed")
                raise CanaryCorruptionError(tag, f)
        self._baseline = live
        if new_cuda:
            torch.cuda.synchronize(device)
        return len(live)


def _validate_budget(density, budget_mb):
    size = density * budget_mb * (1 << 20)
    for name, v in (("density", density), ("budget_mb", budget_mb), ("bytes", size)):
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    return size


class ScatteredCanaryPool:
    def __init__(self):
        self.disarm()

    def disarm(self):
        self._canaries, self._expected = [], None

    def arm(self, density=1.0, *, budget_mb=50.0, seed=DEFAULT_SEED, device=None):
        budget = int(_validate_budget(density, budget_mb))
        self.disarm()
        device = _device(device)
        if budget <= 0:
            return
        if device.type == "cuda":
            limit = torch.cuda.mem_get_info(device)[0] // 20
            if budget > limit:
                warnings.warn("Limiting canaries to 5% of free VRAM", stacklevel=2)
                budget = limit
        rng = random.Random(seed)
        # Shuffle batches in KiB to keep coverage stable across seeds.
        small = (4, 8, 16, 32, 48, 64) * 2 + (128, 256, 512, 4)
        split = budget * 55 // 100 if budget >= 3 << 20 else budget
        slots, gaps, pats = [], [], []
        for remaining, sizes in ((split, small), (budget - split, (1280, 2048))):
            batch = []
            while remaining >= sizes[0] * 1024:
                if not batch:
                    batch = rng.sample(sizes, len(sizes))
                n = min(batch.pop() * 1024, remaining) // 2
                pat = -127 + len(slots) % 63
                slots.append(torch.full((n,), pat, device=device, dtype=torch.int16))
                gaps.append(torch.empty_like(slots[-1]))
                pats.append((pat, pat))
                remaining -= 2 * n
        # Keep every gap live until all slots are placed, then allow allocator reuse.
        self._expected = torch.tensor(pats, dtype=torch.int16, device=device)
        self._canaries = slots

    def verify(self, tag=""):
        if self._canaries:
            pairs = [x for t in self._canaries for x in torch.aminmax(t)]
            bounds = torch.stack(pairs).view(-1, 2)
            if not torch.equal(bounds, self._expected):
                i = int((bounds != self._expected).any(1).nonzero()[0])
                t = self._canaries[i]
                want = torch.full_like(t, -127 + i % 63, device="cpu").view(torch.uint8)
                _damage(tag, f"canary[{i}]", t, want)
        return len(self._canaries)


def _device(device):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_initialized():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _is_stream_capturing(device):
    if device.type == "cuda" and torch.cuda.is_initialized():
        with torch.cuda.device(device):
            return torch.cuda.is_current_stream_capturing()
    return False


class DeviceCanary(AbstractContextManager):
    def __init__(self, device=None):
        self.device = self._initial_device = device
        self._assets, self._scattered = AssetRegistry(), ScatteredCanaryPool()
        self._zones, self._armed = [], False

    @property
    def armed(self):
        return self._armed

    def arm(self, density=None, *, budget_mb=None, seed=None, device=None):
        if density is None:
            density = float(os.getenv(_ENV + "_DENSITY", "1"))
        if budget_mb is None:
            budget_mb = float(os.getenv(_ENV + "_BUDGET_MB", "50"))
        _validate_budget(density, budget_mb)
        seed = int(os.getenv(_ENV + "_SEED", DEFAULT_SEED) if seed is None else seed)
        target = _device(device if device is not None else self.device)
        if _is_stream_capturing(target):
            return
        if self.device is not None and target != _device(self.device):
            self.disarm()
        self._armed, prev = False, self.device
        self._scattered.arm(density, budget_mb=budget_mb, seed=seed, device=target)
        try:
            self.device = _device(target)
            self.snapshot_assets()
        except BaseException:
            self.device = prev
            self._scattered.disarm()
            raise
        self._armed = True

    def disarm(self):
        self._armed, self.device = False, self._initial_device
        self._scattered.disarm()
        self._assets.clear()
        self.clear_red_zones()

    def guarded_tensor(self, shape, dtype, *, device=None, **kw):
        target = self.device if device is None else device
        return self.attach_red_zone(RedZoneBuffer(shape, dtype, device=target, **kw))

    def attach_red_zone(self, rz):
        if self.device is None:
            self.device = rz.view.device
        if rz.view.device != _device(self.device):
            raise ValueError("red zone must be on the canary device")
        self._zones.append(rz)
        return rz

    def clear_red_zones(self):
        self._zones.clear()

    def register_asset(self, spec):
        self._assets.specs.append(spec)

    def _ready_device(self, sync=True):
        device = _device(self.device)
        if _is_stream_capturing(device):
            return None
        if sync and device.type == "cuda":
            torch.cuda.synchronize(device)
            device = _device(device)
        return device

    def snapshot_assets(self):
        if self.device is None and not torch.cuda.is_initialized():
            return self._assets.verify(torch.device("cpu"))
        device = self._ready_device()
        return 0 if device is None else self._assets.verify(device)

    def verify(
        self, tag="", *, sync=True, run_health_probe=True, clear_red_zones=False
    ):
        start, skipped = time.perf_counter(), False
        try:
            if (device := self._ready_device(sync)) is None:
                skipped = True
                return VerifyReport(tag, skipped_reason="cuda_graph_capture")
            if run_health_probe:
                probe = torch.arange(128, device=device) * 3 + 1
                if not torch.equal(probe, torch.arange(1, 385, 3, device=device)):
                    ptr, msg = probe.data_ptr(), "arithmetic mismatch"
                    f = CorruptionFinding("health_probe", "probe", ptr, msg)
                    raise CanaryCorruptionError(tag, f)
            count = len(self._zones)
            for zone in self._zones:
                zone.verify(tag)
            assets = self._assets.verify(device, tag)
            slots = self._scattered.verify(tag)
        finally:
            if clear_red_zones and not skipped:
                self.clear_red_zones()
        elapsed = (time.perf_counter() - start) * 1000
        return VerifyReport(tag, count, assets, slots, elapsed_ms=elapsed)

    @contextmanager
    def bracket_phase(self, tag):
        yield
        self.verify(tag)

    def __exit__(self, *exc):
        self.disarm()


def get_default_canary():
    return _default


def _alias(name):
    def _fn(*args, **kwargs):
        return getattr(get_default_canary(), name)(*args, **kwargs)

    _fn.__name__ = name
    return _fn


_default = DeviceCanary()
arm, verify, disarm = _alias("arm"), _alias("verify"), _alias("disarm")
guarded_tensor = _alias("guarded_tensor")
snapshot_assets, register_asset = _alias("snapshot_assets"), _alias("register_asset")


def canary_enabled_from_env():
    return os.getenv(_ENV, "1").strip().lower() not in {"", "0", "false", "no", "off"}


def pytest_addoption(parser):
    help_text = "Check device memory after tests. Use -x since damaged sentinels persist across tests."
    parser.addoption("--device-canary", action="store_true", help=help_text)
    for name, kind in (("density", float), ("budget-mb", float), ("seed", int)):
        parser.addoption("--device-canary-" + name, type=kind)


def _is_cuda_fatal(exc):
    oom = tuple(getattr(m, "OutOfMemoryError", ()) for m in (torch, torch.cuda))
    seen: set[int] = set()
    pending = [exc]
    while pending:
        if (cur := pending.pop()) is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        cuda = isinstance(cur, RuntimeError) and "cuda" in str(cur).lower()
        if isinstance(cur, oom) or cuda:
            return True
        pending.extend((cur.__context__, cur.__cause__))
    return False


def pytest_configure(config):
    opt = config.getoption
    if not opt("device_canary") or not canary_enabled_from_env():
        return
    import pytest

    opts = {k: opt("device_canary_" + k) for k in ("density", "budget_mb", "seed")}

    class Plugin:
        _tripped = None

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_setup(self, item):
            self._tripped = None
            canary = get_default_canary()
            try:
                if not canary.armed and not item.get_closest_marker("cpu_only"):
                    if torch.cuda.is_available():
                        canary.arm(**opts)
                return (yield)
            except BaseException as exc:
                if isinstance(exc, CanaryCorruptionError) or _is_cuda_fatal(exc):
                    self._tripped = item.nodeid
                raise

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_call(self, item):
            canary = get_default_canary()
            if self._tripped != item.nodeid:
                self._tripped = None
            keep = [weakref.ref(z) for z in canary._zones]
            try:
                result = yield
                # Preserve skip/xfail/failure outcomes; release test zones in finally.
                if canary.armed and not item.get_closest_marker("cpu_only"):
                    canary.verify(item.nodeid)
                return result
            except BaseException as exc:
                if isinstance(exc, CanaryCorruptionError) or _is_cuda_fatal(exc):
                    self._tripped = item.nodeid
                raise
            finally:
                kept = {id(z): z for r in keep if (z := r()) is not None}
                canary._zones[:] = [z for z in canary._zones if id(z) in kept]

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_teardown(self, item, nextitem):
            result = yield
            canary = get_default_canary()
            if nextitem is None and canary.armed and self._tripped != item.nodeid:
                canary.verify(f"{item.nodeid} [teardown]")
            return result

        def pytest_sessionfinish(self):
            get_default_canary().disarm()

    config.pluginmanager.register(Plugin())
