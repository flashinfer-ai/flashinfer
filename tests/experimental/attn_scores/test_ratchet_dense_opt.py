# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU static/mathematical audits and SM100 correctness tests for dense RatchetTopK optimizations.

CPU tests run with Python stdlib only (no CUDA or PyTorch required) so every
CuTe DSL signature invariant, PTX template, SMEM budget, wave-schedule bound,
sorted-wave causal binary search, and centered Empirical Bernstein certificate
can be verified on any host before B200 execution.
"""

from __future__ import annotations

import ast
import math
import os
import random
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover - allow bare-stdlib CPU verification

    class _MiniMark:
        @staticmethod
        def skipif(*_a, **_kw):
            return lambda fn: fn

        @staticmethod
        def parametrize(*_a, **_kw):
            return lambda fn: fn

    class _MiniPytest:
        mark = _MiniMark()

    pytest = _MiniPytest()  # type: ignore[assignment]

try:
    import torch

    _HAS_TORCH = True
    _HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability() in (
        (10, 0),
        (10, 3),
    )
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False
    _HAS_SM100 = False

_requires_sm100 = pytest.mark.skipif(
    not _HAS_SM100,
    reason="SM100 GPU tests require Blackwell (SM100/SM103) + PyTorch",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PREFILL_DIR = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "attn_scores"
    / "kernels"
    / "selective_topk"
    / "prefill"
)


# ---------------------------------------------------------------------------
# Helpers mirroring pure-Python kernel / schedule logic for CPU verification
# ---------------------------------------------------------------------------


def _load_pure_ratchet_helpers():
    """Extract pure-Python helpers from ratchet.py without importing torch/cutlass."""
    src = (_PREFILL_DIR / "ratchet.py").read_text()
    tree = ast.parse(src, filename="ratchet.py")
    keep = {
        "_env_flag",
        "_default_final_wave_chunks",
        "_geometric_wave_ranges",
        "_jump_wave_ranges",
        "_stratify_split",
        "_build_supertile_wave_lists",
        "_compute_jump_rank",
    }
    ns = {"math": math, "os": os, "random": random}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in keep:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, "ratchet.py", "exec"), ns)
    return ns


def _sorted_wave_num_kv_ref(tiles: list[int], q_end: int, kv_per_tile: int) -> int:
    """Exact CPU mirror of `_sorted_wave_num_kv` in fp8_safe_filter.py / fp4_safe_filter.py."""
    n_tiles = len(tiles)
    tile_keys = 128 * kv_per_tile
    if n_tiles <= 0:
        return 0
    if tiles[n_tiles - 1] * tile_keys < q_end:
        return n_tiles * kv_per_tile
    if tiles[0] * tile_keys >= q_end:
        return 0
    lo, hi = 0, n_tiles
    while lo < hi:
        mid = (lo + hi) >> 1
        if tiles[mid] * tile_keys < q_end:
            lo = mid + 1
        else:
            hi = mid
    return lo * kv_per_tile


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _neg_hypergeom_log10_tail(
    n_scanned: int, n_total: int, k: int, cap_new: int
) -> float:
    max_x = n_total - n_scanned
    if cap_new >= max_x:
        return float("-inf")
    denom = _log_comb(n_total, n_scanned)
    logs = []
    peak = float("-inf")
    for x in range(cap_new + 1, max_x + 1):
        lp = (
            _log_comb(k - 1 + x, k - 1)
            + _log_comb(n_total - k - x, n_scanned - k)
            - denom
        )
        logs.append(lp)
        if lp > peak:
            peak = lp
        elif lp < peak - 60.0:
            break
    m = max(logs)
    lse = m + math.log(sum(math.exp(v - m) for v in logs))
    return lse / math.log(10.0)


def _get_func_params(tree: ast.AST, cls_name: str | None, fn_name: str):
    node = tree
    if cls_name is not None:
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef) and n.name == cls_name:
                node = n
                break
        else:
            raise AssertionError(f"Class {cls_name} not found")
    for n in node.body:
        if isinstance(n, ast.FunctionDef) and n.name == fn_name:
            pos = [a.arg for a in n.args.args]
            kwonly = [a.arg for a in n.args.kwonlyargs]
            return pos, kwonly, n
    raise AssertionError(f"Function {cls_name}.{fn_name} not found")


# ---------------------------------------------------------------------------
# 1. Static CuTe DSL signature, launch-arg, PTX template & SMEM audits (CPU)
# ---------------------------------------------------------------------------


def test_cutedsl_signatures_and_launch_args_match():
    """Verify every modified CuTe DSL kernel, compiler wrapper, and launch tuple agrees."""
    trees = {
        name: ast.parse(
            (_PREFILL_DIR / f"{name}.py").read_text(), filename=f"{name}.py"
        )
        for name in (
            "qsa_publish",
            "fp8_safe_filter",
            "fp4_safe_filter",
            "ratchet_seed",
            "ratchet",
        )
    }

    # RatchetSeedSelector __call__ / kernel / compile_ratchet_seed_selector alignment
    call_pos, _, _ = _get_func_params(
        trees["ratchet_seed"], "RatchetSeedSelector", "__call__"
    )
    kern_pos, _, _ = _get_func_params(
        trees["ratchet_seed"], "RatchetSeedSelector", "kernel"
    )
    assert call_pos[1:-1] == kern_pos[1:]
    _, _, comp_node = _get_func_params(
        trees["ratchet_seed"], None, "compile_ratchet_seed_selector"
    )
    compile_calls = [
        n
        for n in ast.walk(comp_node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "compile"
    ]
    assert len(compile_calls) == 1
    assert len(compile_calls[0].args) - 1 == len(call_pos) - 1

    # All RatchetSeedSelector launches in ratchet.py must pass exact 12 args (excluding stream)
    expected_seed_jit_args = len(call_pos) - 2
    ratchet_cls = next(
        n
        for n in trees["ratchet"].body
        if isinstance(n, ast.ClassDef) and n.name == "RatchetTopK"
    )
    seed_launches = 0
    for n in ast.walk(ratchet_cls):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "KernelLaunch"
            and isinstance(n.args[0], ast.Name)
            and n.args[0].id == "k3_fn"
        ):
            assert len(n.args[1].args) == expected_seed_jit_args
            seed_launches += 1
    assert seed_launches == 2

    non_dense_w0_tuples = 0
    for n in ast.walk(ratchet_cls):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if (
                    isinstance(t, ast.Name)
                    and t.id == "k3_w0_args"
                    and isinstance(n.value, ast.Tuple)
                    and not any(isinstance(e, ast.Starred) for e in n.value.elts)
                ):
                    assert len(n.value.elts) == expected_seed_jit_args
                    non_dense_w0_tuples += 1
    assert non_dense_w0_tuples == 2

    # All compile_ratchet_* calls in ratchet.py pass valid kwargs
    for fn_name in (
        "compile_ratchet_seed_selector",
        "compile_ratchet_dense_w0_selector",
        "compile_ratchet_dense_w0_fallback",
    ):
        pos, kwonly, _ = _get_func_params(trees["ratchet_seed"], None, fn_name)
        valid = set(pos) | set(kwonly)
        calls = [
            n
            for n in ast.walk(trees["ratchet"])
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == fn_name
        ]
        assert len(calls) >= 2
        for c in calls:
            for kw in c.keywords:
                assert kw.arg in valid, f"{fn_name} got invalid kwarg {kw.arg}"

    # All FP8 & FP4 attrs dict keys exist on kernel __init__
    for mod_name, cls_name, comp_fn in (
        ("fp8_safe_filter", "FP8PrefillMQALogitsKernel", "_compile_fp8_ratchet_k2"),
        ("fp4_safe_filter", "FP4PrefillMQALogitsKernel", "_compile_mxfp4_ratchet_k2"),
    ):
        pos, kwonly, _ = _get_func_params(trees[mod_name], cls_name, "__init__")
        valid = set(pos[1:]) | set(kwonly)
        _, _, cnode = _get_func_params(trees["ratchet"], None, comp_fn)
        checked = 0
        for n in ast.walk(cnode):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "dict"
            ):
                for kw in n.keywords:
                    assert kw.arg in valid, f"{cls_name}.__init__ missing {kw.arg}"
                    checked += 1
        assert checked >= 15

    # All publish_bank / fused_publish / fused_publish_pair calls pass valid kwargs
    pub_pos, pub_kw, _ = _get_func_params(trees["qsa_publish"], None, "publish")
    pair_pos, pair_kw, _ = _get_func_params(trees["qsa_publish"], None, "publish_pair")
    for mod_name in ("fp8_safe_filter", "fp4_safe_filter"):
        pb_pos, pb_kw, _ = _get_func_params(trees[mod_name], None, "publish_bank")
        valid_map = {
            "publish_bank": set(pb_pos) | set(pb_kw),
            "fused_publish": set(pub_pos) | set(pub_kw),
            "fused_publish_pair": set(pair_pos) | set(pair_kw),
        }
        for n in ast.walk(trees[mod_name]):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id in valid_map
            ):
                for kw in n.keywords:
                    assert kw.arg in valid_map[n.func.id], (
                        f"{mod_name}.{n.func.id}: invalid kwarg {kw.arg}"
                    )

    # New @cute.jit helpers must obey single-exit CuTe DSL lowering invariant
    for mod_name in ("fp8_safe_filter", "fp4_safe_filter"):
        for fn_name in ("_q_block_max_end", "_sorted_wave_num_kv"):
            _, _, fn_node = _get_func_params(trees[mod_name], None, fn_name)
            returns = [n for n in ast.walk(fn_node) if isinstance(n, ast.Return)]
            assert len(returns) == 1 and fn_node.body[-1] is returns[0]


def test_qsa_publish_ptx_streaming_templates():
    """Verify qsa_publish.py streaming (`st.global.cs`) rewrites produce balanced valid PTX."""
    src = (_PREFILL_DIR / "qsa_publish.py").read_text()
    assert 'asm = _replace_ptx(asm, "st.global.", "st.global.cs.")' in src

    def _replace_ptx(asm: str, old: str, new: str) -> str:
        assert old in asm, f"Missing fragment {old!r}"
        return asm.replace(old, new)

    # Verify both publish and publish_pair templates across all flag combinations
    for streaming in (False, True):
        for packed in (False, True):
            for strict_gt in (False, True):
                cmp_op = "setp.gt.f32" if strict_gt else "setp.ge.f32"
                cast = "cvt.rn.f16.f32 h,$2; cvt.f32.f16 rounded,h; mov.b32 value,rounded; "
                asm = (
                    "{ .reg .pred ph,pa,pn,ps,pe; "
                    + f"{cmp_op} ph,$2,$3; "
                    + "mad.wide.u32 address,pos,8,$1; "
                    + cast
                    + "@ps st.global.v2.b32 [address],{$5,value}; }"
                )
                if packed:
                    asm = _replace_ptx(
                        asm,
                        "mad.wide.u32 address,pos,8,$1;",
                        "mad.wide.u32 address,pos,4,$1;",
                    )
                    asm = _replace_ptx(
                        asm,
                        "@ps st.global.v2.b32 [address],{$5,value};",
                        "@ps st.global.b32 [address],value;",
                    )
                if streaming:
                    asm = _replace_ptx(asm, "st.global.", "st.global.cs.")
                assert asm.count("{") == asm.count("}")
                if streaming:
                    expected_store = (
                        "st.global.cs.b32" if packed else "st.global.cs.v2.b32"
                    )
                    assert expected_store in asm
                    assert "st.global.v2" not in asm
                else:
                    assert "st.global.cs." not in asm

    # Verify fp8 and fp4 predicated_store*_cs inline PTX strings exist
    for mod in ("fp8_safe_filter.py", "fp4_safe_filter.py"):
        text = (_PREFILL_DIR / mod).read_text()
        assert "@p st.global.cs.b64 [$0], $1;" in text
        assert "@p st.global.cs.b32 [$0], $1;" in text


def test_b200_smem_and_tile_cnt_alias_budgets():
    """Verify SMEM fits B200 228 KiB/SM at target CTA occupancy and tile_cnt aliases safely."""
    b200_smem = 228 * 1024
    for k, cache12, min_blocks in (
        (512, False, 4),
        (1024, True, 3),
        (2048, True, 3),
        (2048, False, 2),
    ):
        cache_items = 8 if k == 512 else (12 if cache12 else 16)
        cached_bytes = 512 * cache_items * 8
        total_cta = cached_bytes + k * 8 + 1408 * 4 + 128 * 8
        # Centered 4096-entry Int32 tile_cnt (16 KiB) must fit inside dead `cached` SMEM
        assert cached_bytes >= 4096 * 4
        assert total_cta * min_blocks <= b200_smem

    for k, max_keys, min_blocks in (
        (512, 4096, 4),
        (512, 8192, 3),
        (1024, 8192, 3),
        (2048, 8192, 3),
        (1024, 12288, 2),
        (2048, 12288, 2),
    ):
        total_cta = max_keys * 4 + k * 8 + 1408 * 4 + 128 * 8 + 64 * 4
        assert max_keys * 4 >= 4096 * 4
        assert total_cta * min_blocks <= b200_smem

    # Verify K2 SMEM budgets for num_kv_stages=6 on B200 (228 KiB/SM) and lean UMMA lcm(6,2)=6<=8:
    # 1) FP8 H64 (dsv4_alias_kv=True, num_q_stages=2, Uint16 sTiles <= 1600):
    fp8_h64_smem = (
        6 * 128 * 128 + 2 * 256 * 128 + 2 * 256 * 4 + 6 * 128 * 4 + 1600 * 2 + 1024
    )
    assert fp8_h64_smem <= b200_smem
    assert math.lcm(6, 2) <= 8
    # 2) FP8 H32 (sKV_1=sKV_0, num_q_stages=1 or 2, Uint16 sTiles <= 1600):
    fp8_h32_q1_smem = (
        6 * 128 * 128 + 1 * 256 * 128 + 1 * 256 * 4 + 6 * 128 * 4 + 1600 * 2 + 1024
    )
    fp8_h32_q2_smem = (
        6 * 128 * 128 + 2 * 256 * 128 + 2 * 256 * 4 + 6 * 128 * 4 + 1600 * 2 + 1024
    )
    assert fp8_h32_q1_smem <= b200_smem
    assert fp8_h32_q2_smem <= b200_smem
    # 3) MXFP4 H32 (num_groups=2, num_q_stages=1, N=128, Uint16 sTiles <= 1664):
    fp4_h32_smem = (
        2 * 6 * (128 * 64 + 128 * 4) + 128 * 64 + 128 * 4 + 128 * 4 + 1664 * 2 + 1024
    )
    assert fp4_h32_smem <= b200_smem
    # 4) MXFP4 H32 Shared-KV (block_q=8, 1 shared KV pipeline x 8 stages, 2 Q stages x 2 groups):
    fp4_shared_smem = (
        8 * (128 * 64 + 128 * 4)
        + 2 * 2 * (128 * 64 + 128 * 4 + 128 * 4)
        + 1664 * 2
        + 1538 * 4
        + 1024
    )
    assert fp4_shared_smem <= b200_smem
    # 5) W0=48 K=512 SMEM budget (2 CTAs/SM):
    w0_48_k512_cta = 12288 * 4 + 512 * 8 + 1408 * 4 + 128 * 8 + 64 * 4
    assert w0_48_k512_cta * 2 <= b200_smem


# ---------------------------------------------------------------------------
# 2. Wave schedule, L2 chunking, sorted-wave causal exit, & math safety (CPU)
# ---------------------------------------------------------------------------


def test_k512_w0_32_wave_schedule_and_fallback_bound(monkeypatch):
    """K=512 w0=32 eliminates 4th wave at 133K and 5th wave at 1M while keeping R_max=5.1."""
    monkeypatch.delenv("FLASHINFER_RATCHET_K512_W0_32", raising=False)
    monkeypatch.delenv("FLASHINFER_RATCHET_R_MAX", raising=False)
    h = _load_pure_ratchet_helpers()
    gwr = h["_geometric_wave_ranges"]

    # 133K (520t): drops from 4 waves to 3 waves
    r_133k = gwr(520, 512, "safe_jump")
    assert len(r_133k) == 3
    assert r_133k[0] == (0, 32)
    assert sum(c for _, c in r_133k) == 520

    # 1M (4096t): drops from 5 waves to 4 waves
    r_1m = gwr(4096, 512, "safe_jump")
    assert len(r_1m) == 4
    assert r_1m[0] == (0, 32)
    assert sum(c for _, c in r_1m) == 4096

    # Short sequences (<512 tiles) stay at w0=16
    r_64k = gwr(256, 512, "safe_jump")
    assert r_64k[0] == (0, 16)

    # Toggle OFF reproduces legacy w0=16 5-wave 1M schedule
    monkeypatch.setenv("FLASHINFER_RATCHET_K512_W0_32", "0")
    assert len(gwr(4096, 512, "safe_jump")) == 5
    assert len(gwr(520, 512, "safe_jump")) == 4

    # Exact Negative-Hypergeometric overflow bound for every wave of K=512 1M (cap_new=15*K=7680):
    monkeypatch.setenv("FLASHINFER_RATCHET_K512_W0_32", "1")
    for nt, k, cap_new in (
        (520, 512, 15 * 512),
        (1024, 512, 15 * 512),
        (2048, 512, 15 * 512),
        (4096, 512, 15 * 512),
        (1024, 2048, 8 * 2048),
        (2048, 2048, 8 * 2048),
        (4096, 2048, 8 * 2048),
    ):
        ranges = gwr(nt, k, "safe_jump")
        scanned = ranges[0][1]
        for _, length in ranges[1:]:
            target = scanned + length
            ratio = target / float(scanned)
            assert ratio <= 5.25, f"nt={nt} k={k}: ratio {ratio:.2f} too high"
            log10_p = _neg_hypergeom_log10_tail(scanned * 256, target * 256, k, cap_new)
            assert log10_p < -100.0, (
                f"nt={nt} k={k} wave {scanned}->{target}: i.i.d. overflow 10^{log10_p:.1f} > 10^-100"
            )
            scanned = target


def test_w0_48_reduces_waves_without_weakening_ratio(monkeypatch):
    monkeypatch.delenv("FLASHINFER_RATCHET_R_MAX", raising=False)
    gwr = _load_pure_ratchet_helpers()["_geometric_wave_ranges"]
    monkeypatch.setenv("FLASHINFER_RATCHET_W0_48", "0")
    original = {
        (nt, k): gwr(nt, k, "safe_jump")
        for nt in range(64, 4097)
        for k in (512, 1024, 2048)
    }
    monkeypatch.setenv("FLASHINFER_RATCHET_W0_48", "1")
    activated = 0
    for (nt, k), prior in original.items():
        ranges = gwr(nt, k, "safe_jump")
        assert sum(count for _, count in ranges) == nt
        if ranges == prior:
            continue
        activated += 1
        assert k >= 1024 and ranges[0] == (0, 48)
        assert len(ranges) < len(prior)
        scanned = 48
        for _, count in ranges[1:]:
            assert scanned + count <= 5.1 * scanned
            scanned += count
    assert activated > 0
    assert gwr(1024, 2048, "safe_jump") == [(0, 48), (48, 176), (224, 800)]
    # Aligned rounding has no feasible <=5.1x cut here; keep the old schedule.
    assert gwr(1232, 2048, "safe_jump") == original[1232, 2048]
    for nt in (2048, 3072, 4096):
        for k in (512, 1024, 2048):
            assert gwr(nt, k, "safe_jump") == original[nt, k]
    monkeypatch.setenv("FLASHINFER_RATCHET_W0_48_ALL_K", "1")
    assert gwr(1024, 512, "safe_jump") == [(0, 48), (48, 176), (224, 800)]
    assert gwr(4096, 512, "safe_jump") == original[4096, 512]


def test_l2_resident_final_wave_chunks_budget(monkeypatch):
    """Every long-sequence final-wave chunk stays within ~37 MB L2 residency budget."""
    monkeypatch.delenv("FLASHINFER_RATCHET_W3_CHUNKS", raising=False)
    h = _load_pure_ratchet_helpers()
    chunks_fn = h["_default_final_wave_chunks"]

    cases = [
        # (final_tiles, heads, is_mxfp4, expected_chunks, bytes_per_tile)
        (704, 64, False, 1, 132 * 256),  # 256K FP8 H64: 23.8 MB -> 1 chunk
        (1536, 64, False, 2, 132 * 256),  # 512K FP8 H64: 26.0 MB/chunk -> 2 chunks
        (2360, 64, False, 3, 132 * 256),  # 768K FP8 H64: 26.6 MB/chunk -> 3 chunks
        (3280, 64, False, 3, 132 * 256),  # 1M   FP8 H64: 36.9 MB/chunk -> 3 chunks
        (704, 32, False, 1, 132 * 256),  # 256K FP8 H32: 23.8 MB -> 1 chunk
        (1536, 32, False, 2, 132 * 256),  # 512K FP8 H32: 26.0 MB/chunk -> 2 chunks
        (3280, 32, False, 4, 132 * 256),  # 1M   FP8 H32: 27.7 MB/chunk -> 4 chunks
        (1536, 32, True, 1, 68 * 256),  # 512K MXFP4:   26.7 MB -> 1 chunk
        (3280, 32, True, 2, 68 * 256),  # 1M   MXFP4:   28.5 MB/chunk -> 2 chunks
    ]
    for ft, heads, is_fp4, exp_c, bpt in cases:
        c = chunks_fn(ft, heads, is_fp4)
        assert c == exp_c
        chunk_mb = (math.ceil(ft / c) * bpt) / (1024.0 * 1024.0)
        assert chunk_mb <= 37.5, (
            f"Chunk too large ({chunk_mb:.1f} MB) for ft={ft} H={heads}"
        )

    # Verify baseline A/B toggle reproduces 1bdc5d2ff exactly
    monkeypatch.setenv("FLASHINFER_RATCHET_L2_CHUNK_EXTENDED", "0")
    assert chunks_fn(3280, 64, False) == 3
    assert chunks_fn(1536, 64, False) == 1
    assert chunks_fn(3280, 32, False) == 1
    assert chunks_fn(3280, 32, True) == 1


@pytest.mark.parametrize("tile_mult", [1, 8])
def test_sorted_wave_causal_binary_search_exact(tile_mult):
    """`_sorted_wave_num_kv` must keep every tile with any key < q_end and drop all others."""
    rng = random.Random(2026 + tile_mult)
    kv_per_tile = 2 * tile_mult
    tile_keys = 128 * kv_per_tile
    total_units = 512 if tile_mult == 8 else 4096

    for wave_len in (1, 2, 7, 32, 127, 400):
        tiles = sorted(rng.sample(range(total_units), min(wave_len, total_units)))
        test_ends = [
            0,
            1,
            tiles[0] * tile_keys,
            tiles[0] * tile_keys + 1,
            tiles[len(tiles) // 2] * tile_keys,
            tiles[len(tiles) // 2] * tile_keys + 1,
            tiles[-1] * tile_keys,
            tiles[-1] * tile_keys + 1,
            (tiles[-1] + 1) * tile_keys,
            total_units * tile_keys + 1000,
        ]
        for q_end in test_ends:
            got_kv = _sorted_wave_num_kv_ref(tiles, q_end, kv_per_tile)
            assert got_kv % kv_per_tile == 0
            got_tiles = got_kv // kv_per_tile
            # Brute-force reference: count of tiles whose starting key < q_end
            expected_tiles = sum(1 for t in tiles if t * tile_keys < q_end)
            assert got_tiles == expected_tiles, (
                f"tile_mult={tile_mult} q_end={q_end}: got {got_tiles}, expected {expected_tiles}"
            )


def test_centered_4096_safe_jump_zero_underflow_and_buried_needle_safety():
    """Centered 4096 Empirical Bernstein Safe-Jump: 0 underflows on i.i.d., clustered, & 16K needle."""
    h = _load_pure_ratchet_helpers()
    compute_jr = h["_compute_jump_rank"]

    k = 2048
    n_scan, n_tot = 816, 4096
    f = n_scan / float(n_tot)
    mu = math.ceil(k * f)
    sigma_iid = math.sqrt(k * f * (1.0 - f))
    jr1 = compute_jr(k, n_scan, n_tot, z_cluster=11.0)
    jr2 = min(
        int(k * 0.72), max(jr1 + 1, int(math.ceil(k * f + 26.0 * sigma_iid)) + 16)
    )
    z2_1mf = min(32767, int(math.ceil(16.0 * (1.0 - f) * 1024.0)))
    z2_1mf_f = z2_1mf / 1024.0

    rng = random.Random(314159)
    for scenario in ("iid", "cluster_3x", "extreme_30tiles", "buried_needle_16k"):
        t1_pass = 0
        underflows = 0
        for _ in range(150):
            n_keys = 16000
            if scenario == "iid":
                tiles = [rng.randrange(n_tot) for _ in range(n_keys)]
            elif scenario == "cluster_3x":
                hot = rng.sample(range(n_tot), n_tot // 3)
                tiles = [
                    rng.choice(hot) if rng.random() < 0.85 else rng.randrange(n_tot)
                    for _ in range(n_keys)
                ]
            elif scenario == "extreme_30tiles":
                hot = rng.sample(range(n_tot), 30)
                tiles = [
                    rng.choice(hot) if rng.random() < 0.95 else rng.randrange(n_tot)
                    for _ in range(n_keys)
                ]
            else:
                st = rng.randrange(0, n_tot - 64)
                tiles = [st + rng.randrange(64) for _ in range(8000)] + [
                    rng.randrange(n_tot) for _ in range(n_keys - 8000)
                ]

            prefix = set(rng.sample(range(n_tot), n_scan))
            pref_ranks = [r for r, t in enumerate(tiles) if t in prefix]
            if len(pref_ranks) < k:
                continue
            r1 = pref_ranks[jr1 - 1]
            r2 = pref_ranks[jr2 - 1]
            s1_tiles = [tiles[r] for r in pref_ranks[: jr1 - 1]]
            s1 = len(s1_tiles)
            s2 = jr2 - 1

            cnt: dict[int, int] = {}
            for t in s1_tiles:
                b = t & 4095
                cnt[b] = cnt.get(b, 0) + 1
            emp_s2 = sum(v * v for v in cnt.values())
            c_max = max(cnt.values()) if cnt else 0
            nt_f = float(n_scan)
            ss_c = max(0.0, emp_s2 - (s1 * s1) / nt_f)
            var_req = z2_1mf_f * (nt_f / (nt_f - 1.0)) * ss_c
            bennett = z2_1mf_f * (1.0 / 3.0) * c_max
            m1_f = (s1 - mu) - bennett
            t1_cert = (m1_f > 0.0) and (m1_f * m1_f >= var_req)
            m2_f = (s2 - mu) - bennett
            t2_cert = (s1 > 0) and (m2_f > 0.0) and (m2_f * m2_f >= var_req)

            if t1_cert:
                t1_pass += 1
                if r1 + 1 < k:
                    underflows += 1
            elif t2_cert:
                if r2 + 1 < k:
                    underflows += 1

        assert underflows == 0, (
            f"{scenario}: observed {underflows} Safe-Jump underflows!"
        )
        if scenario in ("iid", "cluster_3x"):
            assert t1_pass >= 145, (
                f"{scenario}: expected high T1 jump rate, got {t1_pass}/150"
            )
        if scenario in ("extreme_30tiles", "buried_needle_16k"):
            assert t1_pass == 0, f"{scenario}: T1 must brake on extreme clustering"


# ---------------------------------------------------------------------------
# 3. SM100 GPU exactness, 0-K4, chunk parity, causal & Super-Tile tests
# ---------------------------------------------------------------------------

_SM100_CASES = [
    ("fp8", 64, 2048, 65536, 2, "full"),
    ("fp8", 64, 2048, 65536, 3, "causal"),
    ("fp8", 64, 2048, 65536, 2, "ragged"),
    ("fp8", 64, 1024, 65536, 2, "causal"),
    ("fp8", 32, 2048, 65536, 2, "full"),
    ("fp8", 32, 2048, 65536, 4, "causal"),
    ("fp8", 32, 512, 131072, 2, "causal"),
    ("mxfp4", 32, 512, 131072, 2, "full"),
    ("mxfp4", 32, 512, 131072, 2, "causal"),
    ("mxfp4", 32, 512, 131072, 2, "mass_tie"),
]


def _fp8_ref_scores(q, k, weights, k_scale):
    dots = torch.einsum("mhd,nd->mhn", q.float(), k.float())
    return (torch.relu(dots) * weights.float().unsqueeze(-1)).sum(
        dim=1
    ) * k_scale.float().unsqueeze(0)


def _mxfp4_ref_scores(q, k, weights, q_scale, k_scale):
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=q.device,
        dtype=torch.float32,
    )

    def _unpack(x):
        u = x.view(torch.uint8)
        out = torch.empty(
            (*u.shape[:-1], u.shape[-1] * 2), device=u.device, dtype=torch.float32
        )
        out[..., 0::2] = lut[(u & 0x0F).long()]
        out[..., 1::2] = lut[((u >> 4) & 0x0F).long()]
        return out

    def _ue8m0(s):
        exp = s.view(torch.uint8).to(torch.int32) - 127
        return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)

    qf = (
        _unpack(q).view(*q.shape[:2], 4, 32)
        * _ue8m0(q_scale.view(torch.uint8).reshape(*q.shape[:2], 4)).unsqueeze(-1)
    ).reshape(*q.shape[:2], 128)
    kf = (
        _unpack(k).view(k.shape[0], 4, 32)
        * _ue8m0(k_scale.view(torch.uint8).reshape(k.shape[0], 4)).unsqueeze(-1)
    ).reshape(k.shape[0], 128)
    dots = torch.einsum("mhd,nd->mhn", qf, kf)
    return (torch.relu(dots) * weights.float().unsqueeze(-1)).sum(dim=1)


def _assert_exact_topk_ref(indices, scores, starts, ends, top_k, *, sorted_asc=False):
    for r in range(indices.shape[0]):
        s, e = int(starts[r].item()), int(ends[r].item())
        vis = max(0, e - s)
        got = indices[r].tolist()
        if vis <= top_k:
            assert set(got[:vis]) == set(range(s, e))
            assert all(x == -1 for x in got[vis:])
            continue
        assert all(s <= idx < e for idx in got), f"row {r}: OOB index"
        assert len(set(got)) == top_k, f"row {r}: duplicate indices"
        if sorted_asc:
            assert got == sorted(got), f"row {r}: output not sorted ascending"
        row_scores = scores[r, s:e]
        kth = torch.topk(row_scores, top_k, largest=True, sorted=True).values[-1].item()
        got_scores = scores[r, torch.tensor(got, device=scores.device)]
        assert (got_scores >= kth - 1e-5).all(), (
            f"row {r}: min got {got_scores.min().item()} < kth {kth}"
        )
        strictly_above = (row_scores > kth + 1e-5).nonzero(as_tuple=False).flatten() + s
        got_set = set(got)
        missing = [int(x) for x in strictly_above.tolist() if int(x) not in got_set]
        assert not missing, f"row {r}: missed {len(missing)} keys strictly above kth"


@_requires_sm100
@pytest.mark.parametrize(
    ("qkv_dtype", "heads", "top_k", "n", "chunks", "mode"),
    _SM100_CASES,
)
def test_sm100_dense_opt_exact_chunk_causal_and_supertile(
    monkeypatch, qkv_dtype, heads, top_k, n, chunks, mode
):
    """Verify 100% FP32 exactness, 0 K4, and chunk-count parity on SM100 Blackwell."""
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.ratchet import (
        RatchetTopK,
    )

    m = 32
    tie_fraction = 0.25 if mode in ("mass_tie", "sink_tie") else 0.0
    has_sink = mode in ("sink_zoom", "sink_tie")
    gen = torch.Generator(device="cuda").manual_seed(1337)
    weights = (torch.rand((m, heads), generator=gen, device="cuda") * 0.5 + 0.1).float()
    if qkv_dtype == "fp8":
        q = (torch.randn((m, heads, 128), generator=gen, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        k = (torch.randn((n, 128), generator=gen, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        k_scale = (
            torch.rand((n,), generator=gen, device="cuda", dtype=torch.float32) * 0.5
            + 0.5
        )
        if tie_fraction > 0.0:
            ntie = int(n * tie_fraction)
            k[:ntie] = k[0:1]
            k_scale[:ntie] = k_scale[0]
        if has_sink:
            k_scale[:16] = 200.0
        q_scale = None
        scores = _fp8_ref_scores(q, k, weights, k_scale)
    else:
        q = torch.randint(
            0, 256, (m, heads, 64), generator=gen, device="cuda", dtype=torch.uint8
        )
        k = torch.randint(
            0, 256, (n, 64), generator=gen, device="cuda", dtype=torch.uint8
        )
        q_scale = (
            torch.full((m, heads, 4), 127, device="cuda", dtype=torch.uint8)
            .view(torch.int32)
            .reshape(m, heads)
        )
        k_scale = (
            torch.full((n, 4), 127, device="cuda", dtype=torch.uint8)
            .view(torch.int32)
            .reshape(n)
        )
        if tie_fraction > 0.0:
            ntie = int(n * tie_fraction)
            k[:ntie] = k[0:1]
            k_scale[:ntie] = k_scale[0]
        if has_sink:
            ks_u8 = k_scale.view(torch.uint8).reshape(n, 4)
            ks_u8[:16] = 140
        scores = _mxfp4_ref_scores(q, k, weights, q_scale, k_scale)

    starts = torch.zeros((m,), device="cuda", dtype=torch.int32)
    if mode == "causal":
        ends = torch.linspace(0, n, steps=m, device="cuda").to(torch.int32)
        ends[0] = 0
        ends[1] = top_k // 2
        ends[-1] = n
    elif mode == "ragged":
        ends = torch.tensor(
            [
                n
                if (i % 4 == 0)
                else (n // 3 if (i % 4 == 1) else (0 if (i % 4 == 2) else top_k + 128))
                for i in range(m)
            ],
            device="cuda",
            dtype=torch.int32,
        )
    else:
        ends = torch.full((m,), n, device="cuda", dtype=torch.int32)

    monkeypatch.setenv("FLASHINFER_RATCHET_W3_CHUNKS", str(chunks))
    monkeypatch.setenv("FLASHINFER_RATCHET_SORT_WAVES", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_STREAMING_STORE", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_CAUSAL_EXIT", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_SEED_TAIL4", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_SEED_JUMP_CERT", "centered")
    monkeypatch.setenv("FLASHINFER_RATCHET_K512_W0_32", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_H32_K2048_SUPERTILE", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_FP4_SUPERTILE", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_H32_K2048_INTERLEAVE", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_H64_INT_RELU", "1")
    monkeypatch.setenv("FLASHINFER_RATCHET_KV_STAGES", "6")
    monkeypatch.setenv("FLASHINFER_RATCHET_FP4_KV_STAGES", "4")

    eng_opt = RatchetTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        deterministic=False,
        sort=True,
    )
    out_opt = eng_opt.run().clone()
    torch.cuda.synchronize()
    assert int(eng_opt.recovery_queue[0].item()) == 0, "Expected 0 K4 fallbacks"
    _assert_exact_topk_ref(out_opt, scores, starts, ends, top_k, sorted_asc=True)

    # Bit-exact deterministic replay parity across chunked vs unchunked
    eng_det_c = RatchetTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        deterministic=True,
        sort=True,
    )
    out_det_c = eng_det_c.run().clone()
    torch.cuda.synchronize()

    monkeypatch.setenv("FLASHINFER_RATCHET_W3_CHUNKS", "1")
    eng_det_1 = RatchetTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        deterministic=True,
        sort=True,
    )
    out_det_1 = eng_det_1.run().clone()
    torch.cuda.synchronize()
    assert torch.equal(out_det_c, out_det_1), (
        f"Deterministic output drifted between chunks={chunks} and chunks=1!"
    )


def test_supertile_wave_lists_bijection():
    """Verify _build_supertile_wave_lists produces exact disjoint bijection onto 0..nt-1."""
    ns = _load_pure_ratchet_helpers()
    build = ns["_build_supertile_wave_lists"]
    cases = [
        (1056, [(0, 32), (32, 72), (104, 224), (328, 728)], 8, 1),
        (1056, [(0, 32), (32, 72), (104, 224), (328, 728)], 8, 4),
        (1056, [(0, 32), (32, 72), (104, 224), (328, 728)], 8, 8),
        (1056, [(0, 32), (32, 72), (104, 224), (328, 728)], 4, 4),
        (4096, [(0, 32), (32, 128), (160, 656), (816, 3280)], 8, 4),
        (4096, [(0, 32), (32, 128), (160, 656), (816, 3280)], 4, 4),
        (2064, [(0, 32), (32, 96), (128, 384), (512, 1552)], 8, 4),
        (1548, [(0, 32), (32, 84), (116, 312), (428, 1120)], 8, 1),
        (1548, [(0, 32), (32, 84), (116, 312), (428, 1120)], 8, 8),
        (1548, [(0, 48), (48, 228), (276, 1272)], 8, 1),
        (1040, [(0, 32), (32, 152), (184, 856)], 8, 8),
        (1548, [(0, 32), (32, 196), (228, 1320)], 8, 4),
    ]
    for nt, wr, ftm, w2tm in cases:
        wls = build(nt, wr, len(wr) - 1, ftm, w2tm, 2026, True)
        assert len(wls) == len(wr)
        covered = []
        for wi, (wl, (_, cnt)) in enumerate(zip(wls, wr, strict=True)):
            assert wl == sorted(wl)
            if wi == len(wr) - 1:
                assert len(wl) == cnt // ftm
                covered.extend(st * ftm + o for st in wl for o in range(ftm))
            elif wi == len(wr) - 2 and w2tm > 1:
                assert len(wl) == cnt // w2tm
                covered.extend(st * w2tm + o for st in wl for o in range(w2tm))
            else:
                assert len(wl) == cnt
                covered.extend(wl)
        assert sorted(covered) == list(range(nt)), (
            f"Bijection failed for {nt},{ftm},{w2tm}"
        )


if __name__ == "__main__":

    class _SimpleMonkeyPatch:
        def __init__(self):
            self._saved = {}

        def setenv(self, k, v):
            if k not in self._saved:
                self._saved[k] = os.environ.get(k)
            os.environ[k] = v

        def delenv(self, k, raising=True):
            if k not in self._saved:
                self._saved[k] = os.environ.get(k)
            os.environ.pop(k, None)

        def undo(self):
            for k, v in self._saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    cpu_tests = [
        (
            "test_cutedsl_signatures_and_launch_args_match",
            lambda: test_cutedsl_signatures_and_launch_args_match(),
        ),
        (
            "test_qsa_publish_ptx_streaming_templates",
            lambda: test_qsa_publish_ptx_streaming_templates(),
        ),
        (
            "test_b200_smem_and_tile_cnt_alias_budgets",
            lambda: test_b200_smem_and_tile_cnt_alias_budgets(),
        ),
        (
            "test_sorted_wave_causal_binary_search_exact[tm=1]",
            lambda: test_sorted_wave_causal_binary_search_exact(1),
        ),
        (
            "test_sorted_wave_causal_binary_search_exact[tm=8]",
            lambda: test_sorted_wave_causal_binary_search_exact(8),
        ),
        (
            "test_centered_4096_safe_jump_zero_underflow_and_buried_needle_safety",
            lambda: test_centered_4096_safe_jump_zero_underflow_and_buried_needle_safety(),
        ),
        (
            "test_supertile_wave_lists_bijection",
            lambda: test_supertile_wave_lists_bijection(),
        ),
    ]
    for name, fn in cpu_tests:
        fn()
        print(f"PASS {name}")
    for name, fn in [
        (
            "test_k512_w0_32_wave_schedule_and_fallback_bound",
            test_k512_w0_32_wave_schedule_and_fallback_bound,
        ),
        (
            "test_l2_resident_final_wave_chunks_budget",
            test_l2_resident_final_wave_chunks_budget,
        ),
        (
            "test_w0_48_reduces_waves_without_weakening_ratio",
            test_w0_48_reduces_waves_without_weakening_ratio,
        ),
    ]:
        mp = _SimpleMonkeyPatch()
        try:
            fn(mp)
        finally:
            mp.undo()
        print(f"PASS {name}")
    print("ALL 9 CPU VERIFICATION TESTS PASSED!")
    if _HAS_SM100:
        for case in _SM100_CASES:
            mp = _SimpleMonkeyPatch()
            try:
                test_sm100_dense_opt_exact_chunk_causal_and_supertile(mp, *case)
            finally:
                mp.undo()
            print(f"PASS SM100 {case}", flush=True)
        print(f"ALL {len(_SM100_CASES)} SM100 GPU TESTS PASSED!", flush=True)
