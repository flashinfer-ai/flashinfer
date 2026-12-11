"""Topology keys of arbitrary EP layouts, device-keyed tables and the generic tuner helpers."""

import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest

from . import tuned_table
from .heuristic import MegaMoEHeuristicInput

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "sm120_nvfp4_tuning"
# FlashInfer does not vendor the standalone tuning tools.
needs_tools = pytest.mark.skipif(not TOOLS.is_dir(), reason="standalone tools/sm120_nvfp4_tuning not vendored")

TABLE = dict(schema=1, tables=[
    dict(model="glm53", signature=[4096, 4096, 8, 288], topology="ep4_1numa", entries=[
        dict(tokens=16, knobs=dict(k2_stages=3))]),
    dict(model="glm53", signature=[4096, 4096, 8, 288], topology="ep16_2x2numa", entries=[
        dict(tokens=16, knobs=dict(backend="p2p_split", k2_n=64))]),
    dict(model="glm53", signature=[4096, 4096, 8, 288], topology="ep4_1numa", device=[156, 8, 8], entries=[
        dict(tokens=16, knobs=dict(k2_stages=2))]),
    dict(model="glm53", signature=[4096, 4096, 8, 288], topology="ep32_4h_d4", entries=[
        dict(tokens=16, knobs=dict(backend="p2p_split", k1_stages=4))]),
])


def shape(ep, same, cross, sms=110, tokens=16, hosts=None, domain=None):
    s = MegaMoEHeuristicInput(
        tokens_per_rank=tokens, hidden=4096, intermediate=4096, num_topk=8, num_total_experts=288,
        data_parallel_size=1, tensor_parallel_size=1, expert_parallel_size=ep,
        ep_same_numa_peer_count=same, ep_cross_numa_peer_count=cross, num_sms=sms,
        sm_min_partition=8, sm_partition_alignment=8)
    if hosts:
        tuned_table.with_ep_layout(s, num_hosts=hosts, p2p_domain_size=domain)
    return s


def test_legacy_keys_without_layout_are_unchanged():
    assert tuned_table.layout_of(shape(4, 3, 0)) == "ep4_1numa"
    assert tuned_table.layout_of(shape(8, 3, 4)) == "ep8_2numa"
    assert tuned_table.layout_of(shape(8, 7, 0)) == "ep8_2numa"  # p2p_split folded view
    assert tuned_table.layout_of(shape(16, 3, 12)) == "ep16_2x2numa"
    assert tuned_table.layout_of(shape(16, 15, 0)) == "ep16_2x2numa"


def test_structured_keys_with_layout():
    assert tuned_table.layout_of(shape(4, 3, 0, hosts=1, domain=4)) == "ep4_1numa"
    assert tuned_table.layout_of(shape(8, 7, 0, hosts=1, domain=4)) == "ep8_2numa"
    assert tuned_table.layout_of(shape(16, 15, 0, hosts=2, domain=4)) == "ep16_2x2numa"
    # 4 hosts x 8 GPUs on two NUMA nodes each; 2 hosts x 16 GPUs (8 per NUMA node)
    assert tuned_table.layout_of(shape(32, 3, 28, hosts=4, domain=4)) == "ep32_4h_d4"
    assert tuned_table.layout_of(shape(32, 31, 0, hosts=4, domain=4)) == "ep32_4h_d4"
    assert tuned_table.layout_of(shape(32, 7, 24, hosts=2, domain=8)) == "ep32_2h_d8"
    # EP8 as one P2P domain is not the 2 x 4 layout
    assert tuned_table.layout_of(shape(8, 7, 0, hosts=1, domain=8)) == "ep8_1h_d8"


def test_layout_attributes_do_not_change_policy_keys():
    plain, tagged = shape(16, 15, 0), shape(16, 15, 0, hosts=2, domain=4)
    assert asdict(plain) == asdict(tagged) and plain == tagged


def test_device_keyed_lookup():
    with patch.object(tuned_table, "_load", return_value=TABLE):
        assert tuned_table.lookup(shape(4, 3, 0))["knobs"] == {"k2_stages": 3}
        assert tuned_table.lookup(shape(4, 3, 0, sms=156))["knobs"] == {"k2_stages": 2}
        assert tuned_table.lookup(shape(4, 3, 0, sms=132)) is None
        # the EP4 table also applies with the real layout attached (one P2P domain)
        assert tuned_table.lookup(shape(4, 3, 0, hosts=1, domain=4))["knobs"] == {"k2_stages": 3}
        # folded p2p_split views of EP16 / EP32 find their own tables
        assert tuned_table.lookup(shape(16, 15, 0, hosts=2, domain=4))["knobs"]["k2_n"] == 64
        assert tuned_table.lookup(shape(32, 31, 0, hosts=4, domain=4))["knobs"]["k1_stages"] == 4
        assert tuned_table.lookup(shape(32, 31, 0, hosts=2, domain=8)) is None
        assert tuned_table.table_key(shape(32, 31, 0, hosts=4, domain=4)) == dict(
            signature=[4096, 4096, 8, 288], topology="ep32_4h_d4", device=[110, 8, 8])


def test_cross_domain_backend_rule_beyond_ep16():
    with patch.object(tuned_table, "_load", return_value=TABLE):
        real = shape(32, 3, 28, hosts=4, domain=4)
        assert tuned_table.preferred_ep8_backend(real) == "p2p_split"
        assert tuned_table.preferred_ep8_backend(shape(4, 3, 0)) is None


def _tuner():
    spec = importlib.util.spec_from_file_location("nvfp4_tune_table", TOOLS / "tune_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_tools
def test_tuner_layout_helpers():
    t = _tuner()
    assert t.parse_topology("ep8_2numa") == (8, 1, 4)
    assert t.parse_topology("ep32_2h_d8") == (32, 2, 8)
    assert t.scale_sms((72, 0, 0, 38), (110, 8, 8)) == (72, 0, 0, 38)
    k1, tx, rx, k2 = t.scale_sms((72, 0, 0, 38), (156, 8, 8))
    assert (k1 % 8, tx, rx, k1 + k2) == (0, 0, 0, 156) and k2 >= 8
    single = dict(t.dimensions((4, 1, 4), (110, 8, 8), 16, None, ["p2p_direct"]))
    assert "xnuma_fsplit" not in single and "push_dispatch" in single
    multi = dict(t.dimensions((32, 4, 4), (156, 8, 8), 16, "p2p_split", ["p2p_split"]))
    assert "xnuma_fsplit" in multi and "xnuma_pack" in multi and "k1_t0_prefetch" not in multi
    assert all(sum(v) == 156 for v in multi["sms"] if v)
    assert t.presets(False, 16, ["p2p_direct"])["default_p2p_direct"] == {"backend": None}


@needs_tools
def test_merge_entries_keeps_other_anchors(tmp_path):
    table = dict(schema=1, tables=[dict(model="m", signature=[1, 2, 3, 4], topology="ep32_4h_d4", device=[156, 8, 8],
                                        protocol={}, entries=[dict(tokens=16, knobs={}), dict(tokens=512, knobs={"k1_stages": 3})])])
    out = tmp_path / "t.json"
    out.write_text(json.dumps(table))
    tuned = dict(model="m", signature=[1, 2, 3, 4], ep=32, topology="ep32_4h_d4", device=[156, 8, 8], protocol={},
                 entries=[dict(tokens=16, knobs={"k2_n": 64}, p50_us=1.0, default_us=2.0,
                               confirm=dict(best_us=1.0, default_us=2.0, routes=dict(
                                   balanced=dict(best_us=1.0, default_us=2.0), power_law=dict(best_us=1.0, default_us=2.0))))])
    src = tmp_path / "in.json"
    src.write_text(json.dumps(tuned))
    subprocess.run([sys.executable, str(TOOLS / "merge_table.py"), "--inputs", str(src), "--output", str(out), "--entries"],
                   check=True, capture_output=True)
    merged = json.loads(out.read_text())["tables"]
    assert len(merged) == 1 and merged[0]["device"] == [156, 8, 8]
    assert [(e["tokens"], e["knobs"]) for e in merged[0]["entries"]] == [(16, {"k2_n": 64}), (512, {"k1_stages": 3})]
    # a confirmation that loses on one route keeps the default
    tuned["entries"][0]["confirm"]["routes"]["power_law"] = dict(best_us=3.0, default_us=2.0)
    src.write_text(json.dumps(tuned))
    subprocess.run([sys.executable, str(TOOLS / "merge_table.py"), "--inputs", str(src), "--output", str(out), "--entries"],
                   check=True, capture_output=True)
    assert json.loads(out.read_text())["tables"][0]["entries"][0]["knobs"] == {}


@needs_tools
def test_tuner_skips_rejected_combinations():
    t = _tuner()
    assert t.known_invalid(dict(k2_launch_factor=2, k2_warps=12), 8)
    assert t.known_invalid(dict(k2_launch_factor=2, k2_n=64), 8)
    assert t.known_invalid(dict(k2_launch_factor=2, k2_n=16, k2_tail_reclaim="off"), 8)
    assert t.known_invalid(dict(fc1_utility_postprocess="on", k1_n=64), 8)
    assert not t.known_invalid(dict(k2_launch_factor=2, k2_n=32, k2_warps=8, k2_tail_reclaim="on",
                                    fc1_utility_postprocess="on", k1_n=16), 8)


def _merge():
    spec = importlib.util.spec_from_file_location("nvfp4_merge_table", TOOLS / "merge_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_tools
def test_merge_gate_rule():
    decide = _merge().decide

    def entry(**routes):
        return dict(gate=dict(routes={r: dict(zip(("new_us", "incumbent_us", "default_us"), v)) for r, v in routes.items()}))

    # balanced slower than the incumbent (tuned on balanced) but not than the default: geometric mean decides
    assert decide(entry(balanced=(103.0, 100.0, 104.0), power_law=(90.0, 100.0, 110.0))) == "new"
    # a gain below 0.5 % in the geometric mean keeps the incumbent
    assert decide(entry(balanced=(99.8, 100.0, 110.0), power_law=(99.8, 100.0, 110.0))) == "incumbent"
    # slower than the default on one route: never the new knobs
    assert decide(entry(balanced=(80.0, 100.0, 104.0), power_law=(106.0, 105.0, 105.0))) == "incumbent"
    # an incumbent that breaks the floor is replaced by new knobs that pass it, even without a 0.5 % gain
    assert decide(entry(balanced=(100.0, 100.0, 101.0), power_law=(104.0, 105.0, 104.0))) == "new"
    # neither passes the floor: default
    assert decide(entry(balanced=(110.0, 110.0, 100.0), power_law=(100.0, 100.0, 100.0))) == "default"
    # no incumbent: the floor plus the geometric mean against the default
    assert decide(dict(confirm=dict(routes=dict(balanced=dict(best_us=1.0, default_us=2.0))))) == "new"
    assert decide(dict(confirm=dict(routes=dict(balanced=dict(best_us=2.1, default_us=2.0))))) == "default"


@needs_tools
def test_tuner_incumbent_entry(tmp_path):
    t = _tuner()
    path = tmp_path / "t.json"
    path.write_text(json.dumps(dict(schema=1, tables=[dict(
        model="m", signature=[1, 2, 3, 4], topology="ep8_2numa",
        entries=[dict(tokens=128, knobs={"a": 1}), dict(tokens=512, knobs={"a": 2})])])))
    assert t.incumbent_entry(path, [1, 2, 3, 4], "ep8_2numa", (110, 8, 8), 256)["tokens"] == 128  # tie -> smaller
    assert t.incumbent_entry(path, [1, 2, 3, 4], "ep8_2numa", (110, 8, 8), 300)["tokens"] == 512
    assert t.incumbent_entry(path, [1, 2, 3, 4], "ep8_2numa", (156, 8, 8), 300) is None


@needs_tools
def test_tuner_passes_the_contract_explicitly(tmp_path):
    """The runner defaults to owner_bf16; ordinary_topk trials must say so."""
    import argparse
    t = _tuner()
    for contract in ("ordinary_topk", "owner_bf16"):
        args = argparse.Namespace(work_dir=str(tmp_path / contract), shape=None, model="dsv41", routes="balanced",
                                  numerical_contract=contract, warmup=1, rounds=1)
        flags = t.Tuner(args).runner_args(16, 9341)
        assert flags[flags.index("--numerical_contract") + 1] == contract
