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

The long-sequence programs are the regular V6 split, per-head (E2) and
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
    if length not in (8192, 16384, 32768) and total != 65536:
        return None
    # A single slow head can serialize a regular split. Prefer a native
    # H40 correction route whenever the backend registers one for this batch.
    if h == 40 and j._zx_match(array("i", cu).tobytes(), 4, h, _ARCH, total):
        return None
    if h == 10:
        if total == 65536:
            return "per_head"
        if length <= 16384:
            return "fine"
        return "routed"
    if h == 40 and length == 8192:
        return "chain"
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


def dual_plan(h, t, sms, arch):
    """Use the E2 program to choose between uniform and head-local cuts."""

    if h == 10 and 65521 <= t <= 65536:
        extent, lead, span, count, threshold = 3072, 216, 204, 15, 16
    else:
        raise ValueError("unsupported head count or length")
    if (sms, arch) != (152, "sm_100a"):
        raise ValueError("unsupported dual grid")
    if 2 * ((3 * t + 127) // 128) != extent or lead + (count - 1) * span != extent:
        raise ValueError("invalid recovery extent")
    p = place((t,), h, sms)
    plain = j.v6_launch_of_plan(arch, j.V6Plan(p.rows, True, p.grid, p.offsets), (0, t))
    guard = array("i", plain.words)[4 * len(p.rows) + len(p.offsets) :].tolist()
    if guard != [1, 0, t] or plain.flags or j.E2_PROBE_HEAD != 4:
        raise RuntimeError("changed split table ABI")
    # The first contributor reads the true seed and needs no recovery.
    # The first continuation always accepts the near-start boundary.
    # Later continuations can merge when the gate history is insufficient.
    # Matching each slow item to a block of its own fast head minimizes
    # double work in calls with mixed per-head decay.
    slow = [
        (0, i, cut, span if cut else lead)
        for cut in [0, *range(lead, extent, span)]
        for i in range(h)
    ]
    choices = [[] for _ in range(h)]
    width = p.spans[0]
    for block in range(p.grid):
        lo = block * width
        hi = min(lo + width, h * extent)
        i = (lo + hi - 1) // (2 * extent)
        other = max(0, i * extent - lo) + max(0, hi - (i + 1) * extent)
        choices[i].append((other, block))
    if min(map(len, choices)) < count:
        raise ValueError("slow grid does not fit")
    slots = [sorted(choices[i])[n][1] for n in range(count) for i in range(h)]
    # The no-probe table has the guard, switch width, then four zeroes.
    # Construct it explicitly to avoid an upstream whole-grid vote.
    jobs = [
        [
            (s, i | (j.E2_KIND_FAST << j.E2_KIND_SHIFT), cut, w)
            for s, i, cut, w in p.rows[a:b]
        ]
        for a, b in zip(p.offsets, p.offsets[1:], strict=False)
    ]
    tag = (j.E2_KIND_SLOW << j.E2_KIND_SHIFT) | (lead << j.E2_LEAD_SHIFT)
    for slot, (s, i, cut, w) in zip(slots, slow, strict=True):
        jobs[slot].append((s, i | tag, cut, w))
    offsets = [0]
    rows = []
    for group in jobs:
        rows.extend(group)
        offsets.append(len(rows))
    words = array(
        "i",
        [n for row in rows for n in row] + offsets + guard + [threshold, 0, 0, 0, 0],
    ).tobytes()
    if len(slow) != len(slots) or len(set(slots)) != len(slots):
        raise RuntimeError("invalid slow assignment")
    name = j._E2_ALT_PROGRAMS[arch]
    if name != "cake_gdp_6c898d140623c154a030" or p.grid > sms:
        raise RuntimeError("wrong split consumer")
    return plain._replace(name=name, num_items=len(rows), words=words)


def distribute(rows, order, leaders, grid, tiles):
    """Schedule correction pairs by producer release and actual CTA availability."""
    # Pilot timing estimates in microseconds. These rank work at plan
    # construction only. The consumer enforces the real dependencies.
    free = [0.0] * grid
    ready = {}
    for h, indices in enumerate(order):
        latency = []
        for p, i in enumerate(indices):
            n = rows[i][3]
            cost = 6.0 + n * 4.86 if not p else 21.4 + n * 10.06
            latency.append(cost)
        # Double CTAs produce their first segment before their second segment.
        for p, i in enumerate(indices):
            if i >= grid:
                latency[p] += 21.4 + 10.06 * rows[i - grid][3]
            elif i + grid < len(rows):
                latency[p] += 0.45 * (21.4 + 10.06 * rows[i + grid][3])
            free[i % grid] = max(free[i % grid], latency[p])
        x = max(latency[:2]) + 1.5
        for p in range(1, len(indices)):
            if p + 1 < len(indices):
                x = max(x, latency[p + 1])
            ready[h, p] = x + 1.5
            x += 2.2
        for idx in indices:
            if leaders[idx % grid] >= 0:
                free[idx % grid] = max(free[idx % grid], x + 1.0)
    assigned = [[] for _ in free]

    def key(tile):
        w = tile[0]
        h, p = w >> 21, (w >> 12) & 255
        return ready[h, p], p, h, w & 4095

    groups = []
    for tile in sorted(tiles, key=key):
        if groups and len(groups[-1]) < 2 and key(tile)[:3] == key(groups[-1][0])[:3]:
            groups[-1].append(tile)
        else:
            groups.append([tile])
    for batch in groups:
        tile = batch[0]
        release, _, h, _ = key(tile)
        c = min(
            range(grid),
            key=lambda i: (
                max(release, free[i]),
                len(assigned[i]),
                free[i],
                (i - h) % grid,
            ),
        )
        free[c] = max(release, free[c]) + 2.2 * len(batch)
        assigned[c].extend(batch)
    offsets = [0]
    result = []
    for group in assigned:
        result.extend(x for tile in group for x in tile)
        offsets.append(offsets[-1] + len(group))
    return result + offsets


def _chain_table(t, h, rows, seqs, leaders, ns, name):
    grid = len(leaders)
    cap = max(len(x) for x in seqs)
    tcap = 3 * max(rows[i][3] for ids in seqs for i in ids[1:])
    tiles = []
    for head, ids in enumerate(seqs):
        end = 0
        for p, i in enumerate(ids):
            _, kind, start, n = rows[i]
            if start != end or (kind & 65535) != head or n < 4:
                raise ValueError("noncontiguous chain")
            if p:
                for b in range(0, n, 2):
                    nb = min(2, n - b)
                    tag = (head << 21) | ((nb - 1) << 20) | (p << 12) | b
                    tiles.append(
                        (tag, i * tcap + b, 64 * (start + b), ((nb * 64) << 8) | head)
                    )
            end += n
        if end * 64 != t:
            raise ValueError("incomplete chain")
    words = [x for row in rows for x in row] + [1, 0, t, h, ns, len(tiles), cap]
    for ids in seqs:
        words.extend((ids[0], ids[1], len(ids)))
    words.extend(distribute(rows, seqs, leaders, grid, tiles))
    words.extend(leaders)
    for ids in seqs:
        words.extend(ids[1:] + [0] * (cap + 1 - len(ids)))
    zx = j._zx_result(
        name, h, 0, grid, len(rows), tcap, cap, array("i", words).tobytes()
    )
    return zx._replace(q_end=t, bound=j.ZX_PROBE_BOUND)


def dense40():
    """Pack four extra segment pairs per group of five heads on the two-role ZX build."""
    t = 8192
    name = j._ZX_PROGRAMS["sm_100a"][2 | j.ZX_MI]
    if name != "cake_gdp_23c5a451c4db0d5dddff":
        raise ValueError("unsupported multi-item program")
    rows: list = [None] * 184
    leaders = [-1] * 152
    seqs = []
    for h in range(40):
        group, local = divmod(h, 5)
        base = 4 * group
        z = 72 + 2 * h
        ids = [32 + h, z, z + 1]
        leaders[z] = h << 8
        leaders[z + 1] = (h << 8) | 1
        # A group has 90 remaining blocks. Four CTAs do two items
        # apiece, in order. Each interior head owns one first-pass
        # and one second-pass item, for a maximum of five segments.
        spans = [58, 26, 26]
        if local < 4:
            ids.append(base + local)
            spans.append((18, 14, 10, 6)[local])
        if local:
            ids.append(152 + base + local - 1)
            spans.append((4, 8, 12, 18)[local - 1])
        seqs.append(ids)
        start = 0
        for p, (i, n) in enumerate(zip(ids, spans, strict=True)):
            if rows[i] is not None:
                raise ValueError("duplicate segment")
            rows[i] = (0, h | (j.ZX_ZI_BIT if p else j.ZX_S0_BIT), start, n)
            start += n
    return _chain_table(t, 40, rows, seqs, leaders, 2, name)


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


@lru_cache(maxsize=128)
def plan(cu, h, kind):
    """Return (long launch, number of singletons, optional finer item table)."""
    d = 0 if kind == "pair" else len(cu) - 2
    t = cu[-1] - d
    base = cu if kind == "pair" else (0, t)
    lengths = tuple(b - a for a, b in zip(base, base[1:], strict=False))
    if kind == "per_head":
        fast = dual_plan(h, t, _SMS, _ARCH)
    else:
        p = place(lengths, h, _SMS)
        fast = j.v6_launch_of_plan(
            _ARCH, j.V6Plan(p.rows, True, p.grid, p.offsets), base
        )
    if kind == "pair":
        return fast, 0, None
    alt = None
    if kind == "fine":
        fast, fine = templates(t, fast)
        alt = _rebase_split(fine, cu).words
    fast = _rebase_split(fast, cu)
    if kind in ("intervals", "per_head"):
        return fast, d, None
    if kind == "chain":
        zx = dense40()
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
        ident=("packed", kind, h, cu, zx.name, zx.bound),
    )
    if alt is None:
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
