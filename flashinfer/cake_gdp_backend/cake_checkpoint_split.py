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

"""Parallel prefix states for 40-head GDP with FP32 checkpoints.

The first launch computes the prefix normally. Concurrently, each interior
piece computes its affine map S -> Z + S @ I using the exact split program.
The chain writes the FP32 input of each remaining piece. The second launch
can then run these pieces independently, including their checkpoints. The
last piece needs no map. No gate-dependent cut is needed on this path.
"""

import array
import functools
import math
import re

import torch

from . import _zx_probe, cake_build, cake_jit as j
from .cake_zx_combined import EXACT, _once, build_variant

# Only dense single-sequence launches with enough resident CTAs for every
# chain role. The second number is prefix length as a percentage of one
# interior piece. The latter computes both Z and I in the first launch.
_LAYOUT = {
    ("sm_100a", 148): (3, 154),
    ("sm_103a", 152): (3, 154),
    ("sm_107a", 212): (5, 173),
}
_SUFFIX = 32
_SINGLE = 64


def _omit(src, first, stop):
    """Remove a section delimited by unique statements in a verified program."""
    if src.count(first) != 1 or src.count(stop) != 1:
        raise ValueError(f"Unexpected GDP prefix program near {first!r}")
    begin = src.index(first)
    return src[:begin] + src[src.index(stop, begin) :]


def _states_only(src):
    # The chain still consumes Z and I. It no longer needs the correction
    # tiles, the Q readout of I, or the corresponding A transfers. Retain
    # the state and K barriers and all four end-of-item publications.
    src = _omit(
        src,
        "int zo_w = tid - 128 >> 5;",
        '}\n            asm volatile("barrier.arrive 6, 288;',
    )
    src = _omit(
        src,
        "mbarrier_wait_hint(a_empty_w_addr",
        "\n                    }\n                    cb9c = cb9c + 1;",
    )
    src = _omit(
        src,
        "if (zk10 != 0) {\n                        mbarrier_wait(a_ready_addr",
        "mbarrier_wait(a_ready_addr + (a_cur10) * 8, _phase_a_ready);\n                    mbarrier_wait(uimg_ready_addr",
    )
    src = _omit(src, "mbarrier_wait(a_ready_w_addr", "int kmn_lo10s =")
    src = _omit(
        src,
        "tcgen05_commit_leader(a_empty_w_addr",
        "tcgen05_commit_leader(kq_empty_addr + (kq_cur10) * 8, _elected_15);",
    )
    src = _omit(
        src,
        "if (zk11 != 0) {\n                            if (zp11 != 0)",
        "\n                    }\n                }\n                if (zk11 != 0) {",
    )
    for side in ("lo", "hi"):
        src = _omit(
            src,
            f"if (sh_10 != 0) {{\n                            mbarrier_wait(zqs_{side}_scaled_addr",
            f"mbarrier_wait(zdu_{side}_ready_addr",
        )
    for flag in ("shead0", "slast0", "shead0_y", "slast0_y", "sh_10", "sl_10"):
        src, count = re.subn(rf"int {flag} = [^;]+;", f"int {flag} = 0;", src)
        if count != 1:
            raise ValueError(f"Missing GDP readout flag {flag}")
    # Pass two reads only K and the saved inverse. Reuse the unwritten
    # checkpoint suffix for one 64x64 BF16 tile per expanded chunk.
    src = _once(
        src,
        "kq_full_addr + (kq_cur9) * 8, 32768);",
        "kq_full_addr + (kq_cur9) * 8, zp9 ? 16384 : 32768);",
    )
    src = _once(src, "tma_3d_gmem2smem(q_dst9,", "if (!zp9) tma_3d_gmem2smem(q_dst9,")
    src = _once(src, "if (x9 + 1 -", "if (!zp9 && x9 + 1 -")
    for index in ("i9", "c10"):
        src = _once(
            src, f"(long long){index}) * 16384ll;", f"(long long){index}) * 8192ll;"
        )
    src = src.replace("(long long)num_items * (long long)tcap * 4096ll", "0ll")
    src = src.replace("num_items * tcap * 4096", "0")
    # Skip the local (zero-initialized) output on the interior pieces.
    # The seeded launch writes their only visible output.
    for flag in ("is_head1", "last_in_blk1"):
        src = _once(src, f"if ({flag} != 0)", f"if (!zk1 && {flag} != 0)")
    src = src.replace("if (is_head10 != 0)", "if (!zk10 && is_head10 != 0)")
    src = _once(
        src,
        "if (last10 != 0) {\n                        elect_commit(o_full_addr);",
        "if (!zk10 && last10 != 0) {\n                        elect_commit(o_full_addr);",
    )
    src = _once(src, "if (zp11 == 0)", "if (!zk11 && zp11 == 0)")
    begin = src.index("asm volatile(", src.index("int a_lo10o = "))
    end = src.index("if (zk10 != 0)", begin)
    return src[:begin] + "if (!zk10) {\n" + src[begin:end] + "}\n" + src[end:]


def _render(src, store):
    src = _states_only(src)
    src = _once(
        src,
        "[(long long)num_bids * 32ll] == 0",
        f"[(long long)num_bids * 32ll] != ((flags & {_SINGLE}) ? 2 : 1)",
    )
    src = _once(
        src,
        'extern "C" {',
        "using checkpoint_t = float;\nconstexpr bool vector_store = true;\n"
        + store
        + '\nextern "C" {',
    )
    # The block program does not use the regular split workspace. Pass
    # the leading checkpoint rows there and its disjoint suffix as tws.
    anchor = "const int tid = threadIdx.x;"
    src = _once(
        src,
        anchor,
        anchor + "\n    auto* checkpoints = reinterpret_cast<float*>(split_ws);",
    )
    anchor = "float gamma1 = approx_exp2(cs63);"
    src = _once(
        src,
        anchor,
        """
                    if (!zk1 && c1 && cb1 == 0) {
                        float* dst = checkpoints + ((long long)(blk1 - 1) * num_heads + head_2) * 8192;
                        save_gdp_half(dst, row_top1, lane_quad1, s0);
                        save_gdp_half(dst + 64, row_top1, lane_quad1, s1);
                    }
                    """
        + anchor,
    )
    anchor = "#pragma unroll\n                        for (int group2_2 = 0;"
    src = _once(
        src,
        anchor,
        """
                        if (!zk1) {
                            float* dst = checkpoints + ((long long)(span_2 - 1) * num_heads + head_2) * 8192;
                            save_gdp_half(dst + half2_2 * 64, row_top1, lane_quad1, fsr_2);
                        }
                        """
        + anchor,
    )
    # Publish before each chain multiply, before narrowing the operands.
    for i in (0, 1):
        anchor = f"int zh_it_{i} = zh_z0 + zh_p_{i} - 1;"
        src = _once(
            src,
            anchor,
            anchor
            + f"""
                            #pragma unroll
                            for (int j = 0; j < 32; ++j)
                                output_state[(long long)(zh_p_{i} - 1) * state_stride_slot
                                             + zh_head * 8192 + zh_col + j * 128] = zh_x[j];
""",
        )
    return _once(
        src,
        "long long zh_fo = (long long)zh_seq * state_stride_slot",
        "long long zh_fo = (long long)(zh_P - 1) * state_stride_slot",
    )


@functools.cache
def _module(arch):
    from .cake_checkpoints import _STORE

    entry = cake_build.libraries_by_name()[f"{EXACT}_{arch}"]
    kernel, binding = cake_build._verified_sources(entry)
    src = _render(kernel.read_text(), _STORE)
    bodies = tuple(
        x.replace(EXACT, EXACT + "_prefix") for x in (src, binding.read_text())
    )
    return build_variant("prefix", arch, bodies, binding, entry)


@functools.lru_cache(maxsize=64)
def _plans(arch, sm, total, heads):
    pieces, ratio = _LAYOUT[arch, sm]
    blocks = total // 64
    if heads == 1:
        # Balance the serial map composition against the length of the
        # parallel pieces. Leave between one and two spans for the prefix.
        span = max(math.isqrt(blocks) // 2, (blocks + 97) // 98)
        pieces = (blocks - 1) // span - 1
    else:
        span = round(blocks * 100 / (pieces * 100 + ratio))
    prefix = blocks - span * pieces
    grid = heads * pieces
    # A map saves three 64x64 BF16 tiles per token block. Each suffix
    # block has space for one 64x128 FP32 checkpoint per head.
    assert grid <= sm and prefix > 0 and span > 0
    assert (pieces - 1) * span * 3 * 8192 <= (blocks - prefix) * 32768
    # Interior rows first, so their compact tile indices start at zero.
    rows = [
        (0, h | j.ZX_ZI_BIT, prefix + p * span, span)
        for h in range(heads)
        for p in range(pieces - 1)
    ]
    rows.extend((0, h | j.ZX_S0_BIT, 0, prefix) for h in range(heads))
    roles = [-1] * grid
    units = []
    links = []
    for h in range(heads):
        z = h * (pieces - 1)
        units.extend((grid - heads + h, z, pieces))
        roles[z : z + 2] = [h << 8, (h << 8) + 1]
        links.extend((*range(z, z + pieces - 1), 0))
    # The normal ZX chain descriptors with zero correction tiles.
    words = [v for row in rows for v in row]
    words.extend(
        (1, 0, total, heads, 2, 0, pieces, *units, *([0] * (grid + 1)), *roles, *links)
    )
    seed = j._zx_result(
        EXACT, heads, 0, grid, grid, 0, pieces, array.array("i", words).tobytes()
    )
    offsets = [(prefix + p * span) * 64 for p in range(pieces)] + [total]
    # One CTA per piece and head. A second cut here would repeat the warm-up.
    work = tuple((p, h, 0, 0) for p in range(pieces) for h in range(heads))
    plan = j.V6Plan(work, True, grid, tuple(range(grid + 1)))
    suffix = j.v6_launch_of_plan(arch, plan, offsets)
    bases = array.array("i", [x // 64 for x in offsets[:-1]])
    return seed, suffix._replace(words=suffix.words + bases.tobytes()), prefix, span


def run(arch, sm, launch, values, checkpoints, device_index, stream, regular):
    from . import _item_table, _split_workspace, _zx_buffers

    total, heads = values["total_tokens"], values["num_heads"]
    seed, suffix, prefix, span = _plans(arch, sm, total, heads)
    grid = seed.grid
    device = checkpoints.device
    current = torch.cuda.current_stream(device)
    capturing = torch.cuda.is_current_stream_capturing()

    def table(words):
        return _item_table(None, device, key=words, stream=current, capturing=capturing)

    seeds = table(seed.words)
    tails = table(suffix.words)
    single = total >= 16384
    count = len(launch.words) // 4
    source = values["items"]
    if single:
        solo, tail, first, width = _plans(arch, sm, total, 1)
        header = array.array("i", [solo.grid, len(solo.words) // 4])
        start = count + len(header)
        middle = start + header[1]
        source = table(launch.words + header.tobytes() + solo.words + tail.words)
        count = middle + len(tail.words) // 4
    slots = max(grid, solo.grid + heads - 1) if single else grid
    work = _zx_buffers(
        device, count, grid, slots * 8192 * 4, seed.cws_bytes, current, capturing
    )
    incoming = work.tws[: slots * 8192 * 4].view(torch.float32)
    # The split scans at most 256 expanded chunks. For shorter inputs,
    # prefer the parallel plan once replay reaches about a fifth of T.
    bound = j._ZX_THR_Q * 3 // min(256, total * 3 // (64 * 5))
    _zx_probe.zx_probe(
        values["gate"].data_ptr(),
        source.data_ptr(),
        count,
        work.ctab_ptr,
        work.ctab_words,
        work.mode,
        work.cws_ptr + seed.flag_at,
        seed.flag_bytes // 4,
        rs=0,
        re=total,
        heads=heads,
        total=total,
        window=64,
        windows=8,
        bound=bound,
        csr_at=4 * launch.num_items,
        csr_words=launch.grid + 1,
        arch=arch,
        device_index=device_index,
        stream=stream,
        isolate=single,
    )
    entry = _module(arch).run

    def scan(plan, tail_plan, start_items, end_items, first, width, isolated):
        # The two plans never run together. Align their completion flags so
        # the probe's one clear covers either launch.
        n = plan.grid
        offset = seed.flag_at - plan.flag_at
        assert offset >= 0 and offset + plan.cws_bytes <= seed.cws_bytes
        pieces = n if isolated else n // heads
        # With one physical head h the incoming states use slots p+h.
        # No need to reserve 40 slots for each piece of a single head.
        shared = dict(
            values,
            num_items=n,
            flags=values["flags"] | (_SINGLE if isolated else 0),
            tensormap_workspace=work.tmap(n),
            state_stride_slot=8192 if isolated else values["state_stride_slot"],
        )
        args = dict(
            shared,
            items=start_items,
            output_state=incoming,
            flags=shared["flags"] | j.V6_FLAG_FINAL_STATE,
            split_workspace=checkpoints[:first].view(torch.uint8),
            zx_tile_workspace=checkpoints[first:].view(torch.uint8),
            zx_workspace=work.cws[offset:],
            zx_tile_capacity=width * 3,
        )
        argv = [args[k] for a, k in j._arg_plan(EXACT) if a < 0]
        with j.tvm_ffi.use_raw_stream(j.ffi_cuda_device(device_index), stream):
            entry(*argv, n, 1, 1)
        regular(
            tail_plan,
            dict(
                shared,
                items=end_items,
                num_seqs=pieces,
                initial_state=incoming,
                split_workspace=_split_workspace(
                    device, pieces * heads, 2 * n, current, capturing
                ),
                flags=shared["flags"] | _SUFFIX | j.V6_FLAG_INITIAL_STATE,
            ),
        )

    scan(seed, suffix, seeds, tails, prefix, span, False)
    if single:
        scan(
            solo,
            tail,
            work.ctab[start:middle],
            work.ctab[middle:count],
            first,
            width,
            True,
        )
    # Run the regular split last. The scan borrows storage belonging to
    # heads that have not written their checkpoints yet.
    regular(launch, dict(values, items=work.ctab))
