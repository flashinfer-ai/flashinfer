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

"""Bounded, head-major GDP schedules for a 152-SM Blackwell device.

The long-sequence programs are the regular V6 split and
state-correction (ZX) builds. Keep every table in *batch* coordinates, even
when the prefix is handled separately: the device-side guard compares every
offset at replay. All plan cache entries contain only host data.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
from pathlib import Path

from . import cake_jit as j

_ARCH = "sm_100a"
_SMS = 152


def schedule(cu, h, total):
    """Select only qualified combinations of head count, prefix and tail."""
    if h not in (10, 20, 40, 80) or not 2 <= len(cu) <= 17 or cu[0] or cu[-1] != total:
        return None
    if cu == (0, 36864, 65536):
        return "pair" if h <= 20 else None
    d = len(cu) - 2
    if cu[:-1] != tuple(range(d + 1)):
        return None
    length = total - d
    if h == 40 and (8192 <= length <= 32768 or total == 65536):
        return "chain"
    if length not in (8192, 16384, 32768) and total != 65536:
        return None
    if h == 10:
        return "fine" if length <= 16384 else "chain"
    if h == 20 and length <= 16384:
        return "routed"
    return "intervals"


@dataclass(frozen=True)
class Placement:
    rows: tuple
    offsets: tuple
    spans: tuple

    @property
    def grid(self):
        return len(self.offsets) - 1


def ceil_div(x, y):
    return -(-x // y)


def group_budget(sizes, sm):
    """Minimize the longest aligned strip with at most one grid of CTAs.

    Assign the next slot to the current bottleneck. Quantization can tie
    several allocations, so use unrounded load as a secondary key.
    """
    if not 1 <= len(sizes) <= sm or min(sizes) < 1:
        raise ValueError("invalid batch")
    b = [1] * len(sizes)
    for _ in range(sm - len(sizes)):
        i = max(
            range(len(b)), key=lambda j: (ceil_div(sizes[j], b[j]), sizes[j] / b[j])
        )
        b[i] += 1
    return b


def place(lengths, h, sm):
    if not 1 <= h <= 80 or not 1 <= sm <= 152 or len(lengths) not in (1, 2):
        raise ValueError("unqualified head or grid size")
    chunks = [2 * ceil_div(3 * t, 128) for t in lengths]
    # Each unit is 6 expanded 64-row chunks = 128 complete tokens.
    units = [ceil_div(k, 6) for k in chunks]
    budgets = group_budget([h * k for k in units], sm)
    all_groups = []
    widths = []
    for seq, (p, limit, c) in enumerate(zip(units, budgets, chunks, strict=True)):
        width = ceil_div(p * h, limit)
        widths.append(6 * width)
        if width < 1 or p > 47 * width or p * h * 6 >= 2**31:
            raise ValueError("unsupported maximum scan distance or extent")
        groups = [[] for _ in range(ceil_div(h * p, width))]
        # Emit just the real pieces from each head, in chronological order.
        # Separate sequences can have different strip widths and CTA budgets.
        for head in range(h):
            base = head * p
            begin = 0
            while begin < p:
                i = (base + begin) // width
                end = min(p, (i + 1) * width - base)
                if 6 * begin >= c or end <= begin:
                    raise ValueError("invalid strip")
                groups[i].append((seq, head, 6 * begin, -6 * width))
                begin = end
        for group in groups:
            group.sort(key=lambda row: row[2] != 0)
            if not group or sum(r[2] > 0 for r in group) > 1:
                raise ValueError("a waiting writer could precede another seed")
        if len(groups) > limit:
            raise RuntimeError("overcommitted sequence")
        all_groups.extend(groups)
    offsets = tuple(itertools.accumulate(map(len, all_groups), initial=0))
    if not 0 < len(all_groups) <= sm:
        raise RuntimeError("oversized grid")
    return Placement(
        tuple(itertools.chain.from_iterable(all_groups)), offsets, tuple(widths)
    )


def correction(t, h):
    """Return the correction layout and whether Cake registered it for this tail.

    Reuse the registered long H40 layout when available. The standalone
    schedule uses the same SM100 multi-item generator at the actual length,
    including for tails with a partial last block. The class describes only
    the long sequence. Prefix rows run separately, with a common batch guard.
    """
    data = array("i", (0, t)).tobytes()
    native = j._zx_match(data, 4, h, _ARCH, t)
    if native is not None:
        _, cls = native
        if j._zx_key(cls) != (2 | j.ZX_MI):
            return None, False
    else:
        # Two chain roles per head, two adjacent correction tiles per job.
        cls = (h, t, t, 0, 0, 2, 1000, 1500, j._SG, 2200, 2200, j.ZX_MI | 2)
    zx = j.zx_launch(_ARCH, h, _SMS, 0, data, 4, t, cls)
    if zx is None or zx.name != "cake_gdp_23c5a451c4db0d5dddff":
        return None, False
    if max(zx.cws_bytes, zx.tws_bytes) >= 2**31 or zx.grid > _SMS:
        return None, False
    # The packed cuts tolerate longer recovery than the ordinary split.
    # Switch by the time the 256-chunk recovery limit would serialize a
    # head. Probe units are log2(decay) summed over 64 tokens in Q16.
    factor = 12 if h == 10 else 5
    bound = min(-12000 if h == 10 else -11200, j._ZX_THR_Q * 64 * factor // t)
    return zx._replace(bound=bound), native is not None


def intervals(t):
    # The generated consumer groups chunks into pairs, rounding a
    # positive lookback start down by one if necessary. An odd first
    # end would turn a real seed at zero into an invalid negative read.
    # Every later cut has a complete certified interval after chunk 1.
    if t == 8192:
        extent, lead, width, tail, windows = 384, 24, 27, 27, (256, 5248)
    elif t == 16384:
        extent, lead, width, tail, windows = 768, 54, 51, 54, (768, 6208, 11648)
    else:
        raise ValueError(t)
    cuts = [0, *range(lead, extent, width)]
    if len(cuts) != 15 or lead % 6 or (extent - cuts[-1]) > tail:
        raise ValueError("unrepresentable endpoints")
    rows = []
    for i, cut in enumerate(cuts):
        span = lead if i == 0 else tail if i == 14 else width
        end = min(cut + span, extent)
        if cut and not any(
            max(64, (cut - 256) * 64) <= 3 * lo and 3 * (lo + 128) <= cut * 64
            for lo in windows
        ):
            raise ValueError("uncertified cut")
        # The last owner infers its expected seed-reader count from the
        # span field. The 16K tail deliberately advertises 54, not 51.
        if i == 14 and sum(0 < x <= 256 for x in cuts) != 256 // span:
            raise ValueError("seed count")
        if i < 14 and end != cuts[i + 1]:
            raise ValueError("missing stripe")
        rows.extend((0, head, cut, span) for head in range(10))
    return rows


def templates(t, old):
    rows = intervals(t)
    if old.flags or not old.split or old.name != "cake_gdp_94a25162f6a0185a9748":
        raise ValueError("unrecognized split consumer")
    n = max(old.num_items, len(rows))
    orig = array("i", bytes(old.words))
    offsets = orig[4 * old.num_items : -3]
    if (
        list(orig[-3:]) != [1, 0, t]
        or offsets[-1] != old.num_items
        or len(offsets) > 151
    ):
        raise ValueError("incompatible SM100 plan")

    def emit(data, off):
        pad = [0, 0, 0, 0] * (n - len(data) // 4)
        words = array(
            "i", [*data, *pad, *off, *([off[-1]] * (151 - len(off))), 1, 0, t]
        ).tobytes()
        return old._replace(num_items=n, grid=150, words=words)

    return emit(orig[: 4 * old.num_items], offsets), emit(
        [x for row in rows for x in row], range(151)
    )


def _rebase_split(launch, cu):
    """Replace the single-tail guard and seq field; keep any E2 trailer."""
    d = len(cu) - 2
    w = array("i", launch.words)
    at = 4 * launch.num_items + launch.grid + 1
    if list(w[at : at + 3]) != [1, 0, cu[-1] - d]:
        raise ValueError("unrecognized V6 guard")
    for i in range(0, 4 * launch.num_items, 4):
        w[i] = d
    w[at : at + 3] = array("i", [d + 1, *cu])
    return launch._replace(words=w.tobytes())


def _rebase_chain(zx, cu, h):
    """ZX uses sequence-relative segments but absolute correction tile addresses."""
    d = len(cu) - 2
    w = array("i", bytes(zx.words))
    guard = 4 * zx.num_items
    if list(w[guard : guard + 4]) != [1, 0, cu[-1] - d, h]:
        raise ValueError("unrecognized ZX guard")
    for i in range(0, guard, 4):
        w[i] = d
    # Four metadata words, three words per head, then four words per tile.
    ntile = w[guard + 5]
    tiles = guard + 3 + 4 + 3 * h
    for i in range(tiles + 2, tiles + 4 * ntile, 4):
        w[i] += d
    w[guard : guard + 3] = array("i", [d + 1, *cu])
    return zx._replace(words=w.tobytes(), q=d, q_start=d, q_end=cu[-1])


def _thirds(launch, cu):
    """Delay the first split past a slow prefix on long H40 calls."""
    d = len(cu) - 2
    # Three equal strips per head, rounded to 128 tokens. Each strip is
    # longer than the 256-chunk lookback, so no cut reads the initial seed.
    span = 6 * ceil_div(cu[-1] - d, 3 * 128)
    count = 3 * 40
    if span <= 256 or not count <= launch.grid <= launch.num_items:
        raise ValueError("incompatible three-way split")
    words = array("i", launch.words)
    # Retain the original table size and guard. The last CTAs have no work.
    words[: 4 * count] = array(
        "i", (v for i in range(count) for v in (d, i % 40, i // 40 * span, span))
    )
    at = 4 * launch.num_items
    words[at : at + launch.grid + 1] = array(
        "i", (min(i, count) for i in range(launch.grid + 1))
    )
    return words.tobytes()


@lru_cache(maxsize=128)
def plan(cu, h, kind, route_words):
    """Return (long launch, number of singletons, optional finer item table)."""
    d = 0 if kind == "pair" else len(cu) - 2
    t = cu[-1] - d
    base = cu if kind == "pair" else (0, t)
    lengths = tuple(b - a for a, b in zip(base, base[1:], strict=False))
    p = place(lengths, h, _SMS)
    fast = j.v6_launch_of_plan(_ARCH, j.V6Plan(p.rows, True, p.grid, p.offsets), base)
    if kind == "pair":
        return fast, 0, None
    alt = None
    if kind == "fine":
        fast, fine = templates(t, fast)
        alt = _rebase_split(fine, cu).words
    fast = _rebase_split(fast, cu)
    if kind == "intervals":
        return fast, d, None
    if kind == "chain":
        zx, registered = correction(t, h)
        # Keep the native joint launch for registered intermediate H40
        # schedules and for mixed batches competing with singleton work.
        if h == 40 and cu[-1] == 65536:
            alt = _thirds(fast, cu)
        elif h == 10 or (not d and not registered):
            alt = fast.words
    else:
        zx = j.prefill_v6_launch(
            base,
            num_heads=h,
            num_householder=3,
            sm_count=_SMS,
            arch=_ARCH,
            total_tokens=t,
            state_dtype="f32",
            pool=False,
            hybrid=True,
        ).zx
    if zx is None:
        return None
    zx = _rebase_chain(zx, cu, h)
    # Match the normal launcher's alignment and keep its two tables in one upload.
    align = 4 * j.ZX_TABLE_ALIGN_WORDS
    padded = zx.words + bytes(-len(zx.words) % align)
    zx = zx._replace(
        joint=padded + fast.words,
        at=len(padded) // 4,
        ident=("packed", kind, h, cu, zx.name, zx.bound, route_words),
    )
    fast = fast._replace(name=j._ZX_C_PROGRAMS[fast.name])
    return fast._replace(zx=zx), d, alt


@lru_cache(maxsize=1)
def module():
    from flashinfer.jit.core import gen_jit_spec

    source = Path(__file__).with_name("cake_gdp_packed.cu")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    return gen_jit_spec(
        f"cake_gdp_packed_sm100a_{digest}",
        [source],
        extra_cuda_cflags=["-gencode=arch=compute_100a,code=sm_100a"],
        use_fast_math=False,
    ).build_and_load()
