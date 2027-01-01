# flashinfer: Ulysses backend selection / topology decision layer tests.
# The decision function is pure (probe results injected), so most of this file
# runs without any GPU; the last test probes the real machine when it can.

import fnmatch
import importlib
import multiprocessing as std_mp
import os
import queue as queue_mod
import sys
import time

import pytest
import torch
import torch.distributed as dist

import flashinfer.comm as comm
from flashinfer.comm.ulysses_topology import (
    UlyssesBackendError,
    UlyssesRankTopology,
    _parse_pcie_gid_indices_override,
    _probe_pcie_route,
    _probe_rocev2_gid,
    decide_ulysses_backend,
    probe_ulysses_rank_topology,
    resolve_ulysses_backend,
)
from tests.comm.test_helpers.ulysses import forbid_ipc_and_jit, full_mesh
from tests.comm.test_helpers.distributed import file_rendezvous


def _pcie_mesh(rank_order=None, world_size=8):
    rank_order = list(range(world_size)) if rank_order is None else rank_order
    world_size = len(rank_order)
    uuids = [f"GPU-fake-{physical}" for physical in rank_order]
    numa = [physical // 4 for physical in rank_order]
    return [
        UlyssesRankTopology(
            rank=rank,
            hostname="hostA",
            device_index=rank,
            device_uuid=uuids[rank],
            pci_bus_id=f"0000:{rank_order[rank]:02x}:00.0",
            numa_node=numa[rank],
            nic_name=f"mlx5_{rank_order[rank]}",
            gid_index=rank_order[rank] + 2,
            gid_family="ipv4",
            peer_p2p={uuids[peer]: True for peer in range(world_size) if peer != rank},
            peer_nvlink={
                uuids[peer]: False for peer in range(world_size) if peer != rank
            },
        )
        for rank in range(world_size)
    ]


def _write_gid_entry(
    sysfs_root, nic_name, index, *, gid="::ffff:10.0.0.1", gid_type="RoCE v2"
):
    port_root = sysfs_root / "class/infiniband" / nic_name / "ports/1"
    (port_root / "gids").mkdir(parents=True, exist_ok=True)
    (port_root / "gid_attrs/types").mkdir(parents=True, exist_ok=True)
    (port_root / "gids" / str(index)).write_text(gid)
    (port_root / "gid_attrs/types" / str(index)).write_text(gid_type)


# ---- PCIe RoCE GID policy --------------------------------------------------


def test_gid_indices_override_unset_or_empty(monkeypatch):
    monkeypatch.delenv("FLASHINFER_ULYSSES_PCIE_GID_INDICES", raising=False)
    assert _parse_pcie_gid_indices_override() is None
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_GID_INDICES", "")
    assert _parse_pcie_gid_indices_override() is None


def test_gid_indices_override_is_rank_ordered(monkeypatch):
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_GID_INDICES", " 2, 3,4,5, 6,7,8, 9 ")
    assert _parse_pcie_gid_indices_override() == (2, 3, 4, 5, 6, 7, 8, 9)


@pytest.mark.parametrize(
    "value",
    [
        "0,1,2,3,4,5,6,",
        "0,1,2,3,4,5,6,-1",
        "0,1,2,3,4,5,6,+7",
        "0,1,2,3,4,5,6,0x7",
        "0,1,2,3,4,5,6,2147483648",
        "   ",
    ],
)
def test_gid_indices_override_rejects_malformed_values(monkeypatch, value):
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_GID_INDICES", value)
    with pytest.raises(ValueError, match="FLASHINFER_ULYSSES_PCIE_GID_INDICES"):
        _parse_pcie_gid_indices_override()


@pytest.mark.parametrize("value", ["7", "3,3,5,7", "0,1,2,3,4,5,6,7"])
def test_gid_indices_override_accepts_per_rank_counts(monkeypatch, value):
    """One entry per rank, however many ranks the group has."""
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_GID_INDICES", value)
    expected = tuple(int(v) for v in value.split(","))
    assert _parse_pcie_gid_indices_override() == expected


def test_gid_probe_selects_lowest_usable_entry(tmp_path):
    # a routable IPv6 entry below the IPv4 ones: IPv4 is still preferred
    _write_gid_entry(tmp_path, "mlx5_0", 0, gid="2001:db8::1")
    _write_gid_entry(tmp_path, "mlx5_0", 1, gid_type="IB/RoCE v1")
    _write_gid_entry(tmp_path, "mlx5_0", 5, gid="::ffff:0.0.0.0")  # unspecified
    _write_gid_entry(
        tmp_path, "mlx5_0", 3, gid="0000:0000:0000:0000:0000:ffff:0a00:0008"
    )
    _write_gid_entry(tmp_path, "mlx5_0", 10, gid="::ffff:10.0.0.10")

    assert _probe_rocev2_gid("mlx5_0", sysfs_root=tmp_path) == (3, "ipv4")


def _write_ipv6_only_gid_table(sysfs_root, nic_name="mlx5_0"):
    # The layout an IPv6-only RoCE NIC reports: MAC-derived link-local default
    # GIDs at 0/1 and a unique-local address at 2/3, each as RoCE v1 then v2.
    link_local = "fe80:0000:0000:0000:b65c:b5ff:fe1e:4932"
    unique_local = "fdbb:dc61:0001:0000:0000:0000:0000:0014"
    _write_gid_entry(sysfs_root, nic_name, 0, gid=link_local, gid_type="IB/RoCE v1")
    _write_gid_entry(sysfs_root, nic_name, 1, gid=link_local)
    _write_gid_entry(sysfs_root, nic_name, 2, gid=unique_local, gid_type="IB/RoCE v1")
    _write_gid_entry(sysfs_root, nic_name, 3, gid=unique_local)


def test_gid_probe_selects_routable_ipv6_on_ipv6_only_nic(tmp_path):
    _write_ipv6_only_gid_table(tmp_path)

    assert _probe_rocev2_gid("mlx5_0", sysfs_root=tmp_path) == (3, "ipv6")


def test_gid_probe_prefers_ipv4_on_dual_stack_nic(tmp_path):
    _write_ipv6_only_gid_table(tmp_path)
    _write_gid_entry(tmp_path, "mlx5_0", 5, gid="::ffff:10.0.0.5")

    assert _probe_rocev2_gid("mlx5_0", sysfs_root=tmp_path) == (5, "ipv4")


def test_gid_probe_override_can_select_ipv6_on_dual_stack_nic(tmp_path):
    _write_ipv6_only_gid_table(tmp_path)
    _write_gid_entry(tmp_path, "mlx5_0", 5, gid="::ffff:10.0.0.5")

    assert _probe_rocev2_gid("mlx5_0", requested_index=3, sysfs_root=tmp_path) == (
        3,
        "ipv6",
    )


@pytest.mark.parametrize(
    "gid",
    [
        "fe80::1",  # link-local, lower edge of fe80::/10
        "febf::1",  # link-local, upper edge of fe80::/10
        "::",  # unspecified (an empty GID table slot)
        "::1",  # loopback
        "ff02::1",  # multicast
        "::ffff:0.0.0.0",  # unspecified IPv4-mapped
    ],
)
def test_gid_probe_raises_when_no_entry_is_usable(tmp_path, gid):
    _write_gid_entry(tmp_path, "mlx5_0", 0, gid=gid)
    _write_gid_entry(
        tmp_path, "mlx5_0", 1, gid="::ffff:10.0.0.1", gid_type="IB/RoCE v1"
    )

    with pytest.raises(RuntimeError, match="no usable RoCE v2 GID"):
        _probe_rocev2_gid("mlx5_0", sysfs_root=tmp_path)


def test_gid_probe_override_selects_one_of_multiple_candidates(tmp_path):
    _write_gid_entry(tmp_path, "mlx5_0", 2, gid="::ffff:10.0.0.2")
    _write_gid_entry(tmp_path, "mlx5_0", 10, gid="::ffff:10.0.0.10")

    assert _probe_rocev2_gid("mlx5_0", requested_index=10, sysfs_root=tmp_path) == (
        10,
        "ipv4",
    )


@pytest.mark.parametrize("requested_index", [1, 11])
def test_gid_probe_override_cannot_force_invalid_entry(tmp_path, requested_index):
    _write_gid_entry(tmp_path, "mlx5_0", 2, gid="::ffff:10.0.0.2")
    _write_gid_entry(tmp_path, "mlx5_0", 1, gid_type="IB/RoCE v1")

    with pytest.raises(RuntimeError, match=f"selects index {requested_index}"):
        _probe_rocev2_gid(
            "mlx5_0", requested_index=requested_index, sysfs_root=tmp_path
        )


def test_gid_probe_override_cannot_force_link_local_ipv6(tmp_path):
    _write_ipv6_only_gid_table(tmp_path)

    with pytest.raises(RuntimeError, match=r"selects index 1 .*usable: \[3\]"):
        _probe_rocev2_gid("mlx5_0", requested_index=1, sysfs_root=tmp_path)


# ---- PCIe NIC routing (FLASHINFER_ULYSSES_PCIE_NICS) ------------------------


class _SysfsPath:
    """In-memory stand-in for the pathlib.Path calls of the PCIe route probe.

    PCI addresses hold colons, which Windows rejects in file names, so the
    device tree below cannot be built under tmp_path there; this class keeps
    it in a dict instead.
    """

    def __init__(self, nodes=None, parts=()):
        # parts -> None (directory), str (file text) or _SysfsPath (symlink target)
        self._nodes = {} if nodes is None else nodes
        self.parts = parts

    @property
    def name(self):
        return self.parts[-1]

    def __truediv__(self, child):
        return _SysfsPath(self._nodes, (*self.parts, child))

    def resolve(self, strict=False):
        parts = ()
        for part in self.parts:
            parts = (*parts, part)
            target = self._nodes.get(parts)
            if isinstance(target, _SysfsPath):
                parts = target.resolve().parts
        if strict and parts not in self._nodes:
            raise FileNotFoundError("/".join(parts))
        return _SysfsPath(self._nodes, parts)

    def exists(self):
        return self.resolve().parts in self._nodes

    def glob(self, pattern):
        parent = self.resolve().parts
        return [
            _SysfsPath(self._nodes, parts)
            for parts in sorted(self._nodes)
            if parts[:-1] == parent and fnmatch.fnmatchcase(parts[-1], pattern)
        ]

    def mkdir(self, parents=False):
        first = 1 if parents else max(len(self.parts), 1)
        for depth in range(first, len(self.parts) + 1):
            self._nodes.setdefault(self.parts[:depth], None)

    def read_text(self):
        return self._nodes[self.resolve(strict=True).parts]

    def write_text(self, text):
        self._nodes[self.resolve().parts] = text

    def symlink_to(self, target):
        self._nodes[self.parts] = target

    def unlink(self):
        del self._nodes[self.parts]

    rmdir = unlink


@pytest.fixture(
    params=[
        pytest.param(
            "disk",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="PCI addresses are not valid Windows file names",
            ),
        ),
        "memory",
    ]
)
def pcie_sysfs(request, tmp_path):
    """Root of an empty fake sysfs tree, on disk or in memory.

    Every platform but Windows runs each case on both roots, which checks the
    stand-in against the real file system.
    """
    return tmp_path if request.param == "disk" else _SysfsPath()


def _write_pcie_device_tree(sysfs_root):
    """GPU and mlx5_0 behind one switch; mlx5_1 behind another.

    Leaf directories carry PCI-address names like the real devices tree: the
    tie-break in _probe_pcie_route parses the resolved GPU leaf name.
    """
    gpu = sysfs_root / "devices" / "pci0000:00" / "switch_a" / "0000:06:00.0"
    near = sysfs_root / "devices" / "pci0000:00" / "switch_a" / "0000:07:00.0"
    far = sysfs_root / "devices" / "pci0000:00" / "switch_b" / "0000:17:00.0"
    for node in (gpu, near, far):
        node.mkdir(parents=True)
    (gpu / "numa_node").write_text("0\n")
    (sysfs_root / "bus" / "pci" / "devices").mkdir(parents=True)
    (sysfs_root / "bus" / "pci" / "devices" / "0000:06:00.0").symlink_to(gpu)
    for name, target in (("mlx5_0", near), ("mlx5_1", far)):
        entry = sysfs_root / "class" / "infiniband" / name
        entry.mkdir(parents=True)
        (entry / "device").symlink_to(target)
    return "0000:06:00.0"


def test_pcie_nics_unset_or_empty_routes_by_distance(pcie_sysfs, monkeypatch):
    bus = _write_pcie_device_tree(pcie_sysfs)
    monkeypatch.delenv("FLASHINFER_ULYSSES_PCIE_NICS", raising=False)
    assert _probe_pcie_route(bus, 0, sysfs_root=pcie_sysfs) == (0, "mlx5_0")
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_NICS", "")
    assert _probe_pcie_route(bus, 0, sysfs_root=pcie_sysfs) == (0, "mlx5_0")


def test_pcie_nics_override_is_rank_ordered_and_stripped(pcie_sysfs, monkeypatch):
    bus = _write_pcie_device_tree(pcie_sysfs)
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_NICS", " mlx5_1 , mlx5_0 ")
    assert _probe_pcie_route(bus, 0, sysfs_root=pcie_sysfs)[1] == "mlx5_1"
    assert _probe_pcie_route(bus, 1, sysfs_root=pcie_sysfs)[1] == "mlx5_0"


@pytest.mark.parametrize("value", ["mlx5_0,,mlx5_1", ",", "   "])
def test_pcie_nics_override_rejects_empty_entries(pcie_sysfs, monkeypatch, value):
    bus = _write_pcie_device_tree(pcie_sysfs)
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_NICS", value)
    with pytest.raises(ValueError, match="FLASHINFER_ULYSSES_PCIE_NICS"):
        _probe_pcie_route(bus, 0, sysfs_root=pcie_sysfs)


def test_pcie_nics_override_rejects_rank_past_entries(pcie_sysfs, monkeypatch):
    bus = _write_pcie_device_tree(pcie_sysfs)
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_NICS", "mlx5_0,mlx5_1")
    with pytest.raises(ValueError, match="2 entries but this is rank 2"):
        _probe_pcie_route(bus, 2, sysfs_root=pcie_sysfs)


def test_pcie_nics_override_rejects_unknown_device(pcie_sysfs, monkeypatch):
    bus = _write_pcie_device_tree(pcie_sysfs)
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_NICS", "mlx5_99")
    with pytest.raises(RuntimeError, match="'mlx5_99' does not exist"):
        _probe_pcie_route(bus, 0, sysfs_root=pcie_sysfs)


def test_pcie_nics_probe_raises_without_any_mlx5(pcie_sysfs, monkeypatch):
    bus = _write_pcie_device_tree(pcie_sysfs)
    monkeypatch.delenv("FLASHINFER_ULYSSES_PCIE_NICS", raising=False)
    for name in ("mlx5_0", "mlx5_1"):
        (pcie_sysfs / "class" / "infiniband" / name / "device").unlink()
        (pcie_sysfs / "class" / "infiniband" / name).rmdir()
    with pytest.raises(RuntimeError, match="no mlx5 RDMA devices found"):
        _probe_pcie_route(bus, 0, sysfs_root=pcie_sysfs)


def test_pcie_probe_rejects_unknown_numa_node(pcie_sysfs, monkeypatch):
    bus = _write_pcie_device_tree(pcie_sysfs)
    gpu = (pcie_sysfs / "bus" / "pci" / "devices" / bus).resolve()
    (gpu / "numa_node").write_text("-1\n")
    monkeypatch.delenv("FLASHINFER_ULYSSES_PCIE_NICS", raising=False)
    with pytest.raises(RuntimeError, match="NUMA node is unknown"):
        _probe_pcie_route(bus, 0, sysfs_root=pcie_sysfs)


# ---- pure decision layer ---------------------------------------------------


@pytest.mark.parametrize("world_size", [2, 4, 6, 8])
def test_full_mesh_selects_nvlink(world_size):
    d = decide_ulysses_backend("auto", full_mesh(world_size))
    assert d.backend == "nvlink"
    assert f"{world_size} ranks" in d.reason


@pytest.mark.parametrize("world_size", [1, 3, 5, 7, 9, 16])
def test_unsupported_world_size_falls_back(world_size):
    d = decide_ulysses_backend("auto", full_mesh(world_size))
    assert d.backend == "nccl"
    assert f"world size {world_size}" in d.reason


def test_requested_nccl_short_circuits():
    # Explicit NCCL must not even look at probe results.
    broken = full_mesh(4)
    broken[0].probe_error = "boom"
    d = decide_ulysses_backend("nccl", broken)
    assert d.backend == "nccl"
    assert "requested" in d.reason


def test_multi_node_falls_back():
    topos = full_mesh(4)
    topos[3].hostname = "hostB"
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "multiple hosts" in d.reason


def test_probe_error_falls_back():
    topos = full_mesh(4)
    topos[2].probe_error = "NVMLError: Driver Not Loaded"
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "rank 2" in d.reason and "Driver Not Loaded" in d.reason


def test_asymmetric_p2p_falls_back():
    topos = full_mesh(4)
    # one missing direction (3 -> 1) breaks the full mesh
    del topos[3].peer_p2p[topos[1].device_uuid]
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "no P2P access from rank 3" in d.reason


def test_missing_nvlink_pair_falls_back():
    topos = full_mesh(4)
    # P2P reachable (e.g. over PCIe) but the concrete pair has no NVLink
    topos[0].peer_nvlink[topos[2].device_uuid] = False
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "no NVLink between rank 0" in d.reason


def test_pair_probe_error_reported_as_diagnostic():
    topos = full_mesh(4)
    # NVML broke for this concrete pair: must surface the diagnostic, not
    # masquerade as a verified missing physical link
    topos[0].peer_nvlink[topos[2].device_uuid] = False
    topos[0].pair_errors[topos[2].device_uuid] = "NVML unknown error"
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "NVLink probe failed between rank 0 and rank 2" in d.reason
    assert "NVML unknown error" in d.reason


def test_unknown_identity_falls_back():
    topos = full_mesh(2)
    topos[1].device_uuid = ""
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "identity unknown" in d.reason


def test_duplicate_physical_gpu_falls_back():
    topos = full_mesh(2)
    topos[1].device_uuid = topos[0].device_uuid
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "same physical GPU" in d.reason


def test_malformed_ranks_fall_back():
    topos = full_mesh(2)
    topos[1].rank = 5
    d = decide_ulysses_backend("auto", topos)
    assert d.backend == "nccl"
    assert "malformed" in d.reason


def test_forced_nvlink_ok_onfull_mesh():
    d = decide_ulysses_backend("nvlink", full_mesh(8))
    assert d.backend == "nvlink"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: setattr(t[0], "probe_error", "boom"),
        lambda t: setattr(t[1], "hostname", "hostB"),
        lambda t: t[1].peer_nvlink.update({t[0].device_uuid: False}),
        lambda t: setattr(t[0], "device_uuid", ""),
    ],
)
def test_forced_nvlink_raises_with_reason(mutate):
    topos = full_mesh(4)
    mutate(topos)
    with pytest.raises(UlyssesBackendError, match="backend='nvlink' requested but"):
        decide_ulysses_backend("nvlink", topos)


def test_forced_nvlink_raises_on_unsupported_world_size():
    with pytest.raises(UlyssesBackendError, match="world size 3"):
        decide_ulysses_backend("nvlink", full_mesh(3))


def test_invalid_backend_value():
    with pytest.raises(ValueError, match="backend must be one of"):
        decide_ulysses_backend("magic", full_mesh(2))


def test_explicit_pcie_builds_rank_order_independent_plan():
    topos = _pcie_mesh([4, 1, 6, 3, 0, 5, 2, 7])
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.backend == "pcie"
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "rdma"
    assert decision.pcie_plan.numa_nodes == tuple(t.numa_node for t in topos)
    assert decision.pcie_plan.nic_names == tuple(t.nic_name for t in topos)
    assert decision.pcie_plan.gid_indices == tuple(t.gid_index for t in topos)


@pytest.mark.parametrize("world_size", [1, 2])
def test_explicit_pcie_selects_p2p_for_small_world_sizes(world_size):
    decision = decide_ulysses_backend("pcie", full_mesh(world_size))
    assert decision.backend == "pcie"
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert decision.pcie_plan.gid_indices == ()
    assert "CUDA P2P route planned" in decision.reason
    # Below PCIE_AUTO_RDMA_WORLD_SIZES the plan is P2P by choice, not fallback.
    assert "unavailable" not in decision.reason


@pytest.mark.parametrize("world_size", [2, 4])
def test_explicit_pcie_small_world_rejects_missing_p2p_pair(world_size):
    topos = full_mesh(world_size)
    topos[-1].peer_p2p[topos[0].device_uuid] = False
    with pytest.raises(UlyssesBackendError, match="no CUDA P2P access"):
        decide_ulysses_backend("pcie", topos)


@pytest.mark.parametrize("world_size", [4, 8])
def test_explicit_pcie_falls_back_to_all_p2p_when_rdma_is_unavailable(world_size):
    decision = decide_ulysses_backend("pcie", full_mesh(world_size))
    assert decision.backend == "pcie"
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert "all-RDMA unavailable" in decision.reason


def test_explicit_pcie_falls_back_when_two_ranks_share_one_nic():
    # Each rank picks its NIC from local sysfs distance, so a BIOS whose PCI
    # enumeration defeats the tie break can hand two GPUs behind one switch the
    # same device. Nothing downstream would notice: both ranks open it with
    # distinct QPNs and silently halve their cross-NUMA bandwidth. The decision
    # layer sees the whole rank-ordered plan and must reject it.
    topos = _pcie_mesh()
    topos[1].nic_name = topos[0].nic_name
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.backend == "pcie"
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert "more than one rank" in decision.reason
    assert "FLASHINFER_ULYSSES_PCIE_NICS" in decision.reason


@pytest.mark.parametrize("world_size", [4, 8])
def test_explicit_pcie_auto_prefers_rdma_from_four_ranks(world_size):
    decision = decide_ulysses_backend("pcie", _pcie_mesh(world_size=world_size))
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "rdma"
    assert "all-RDMA route planned" in decision.reason
    assert len(set(decision.pcie_plan.nic_names)) == world_size
    assert decision.pcie_plan.gid_indices == tuple(range(2, 2 + world_size))


def test_explicit_pcie_falls_back_when_gid_probe_fails():
    topos = _pcie_mesh()
    topos[3].gid_error = "multiple usable IPv4 RoCE v2 GIDs"

    decision = decide_ulysses_backend("pcie", topos)

    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert decision.pcie_plan.gid_indices == ()
    assert "RoCE GID probe failed on rank 3" in decision.reason


@pytest.mark.parametrize(
    ("route", "transport"), [("auto", "rdma"), ("rdma", "rdma"), ("hybrid", "hybrid")]
)
@pytest.mark.parametrize("pinned", [False, True])
def test_explicit_pcie_plans_rdma_routes_over_ipv6_gids(route, transport, pinned):
    # pinned: the documented remedy for a group mixing dual-stack and IPv6-only
    # NICs, FLASHINFER_ULYSSES_PCIE_GID_INDICES naming an IPv6 entry per rank
    topos = _pcie_mesh()
    selected = tuple(t.gid_index for t in topos)
    for topo in topos:
        topo.route = route
        topo.gid_family = "ipv6"
        topo.gid_indices_override = selected if pinned else None

    decision = decide_ulysses_backend("pcie", topos)

    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == transport
    assert decision.pcie_plan.gid_indices == selected


@pytest.mark.parametrize("route", ["rdma", "hybrid"])
def test_explicit_pcie_falls_back_on_mixed_gid_families(route):
    # Each rank prefers IPv4 independently, so a group mixing dual-stack and
    # IPv6-only NICs selects both families; no QP can join them.
    topos = _pcie_mesh()
    for topo in topos:
        topo.route = route
        topo.gid_family = "ipv4"
    topos[5].gid_family = "ipv6"

    decision = decide_ulysses_backend("pcie", topos)

    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert decision.pcie_plan.gid_indices == ()
    assert "different address families" in decision.reason
    assert "FLASHINFER_ULYSSES_PCIE_GID_INDICES" in decision.reason


def test_explicit_pcie_falls_back_on_inconsistent_gid_overrides():
    topos = _pcie_mesh()
    selected = tuple(t.gid_index for t in topos)
    for topo in topos:
        topo.gid_indices_override = selected
    topos[7].gid_indices_override = selected[:-1] + (99,)

    decision = decide_ulysses_backend("pcie", topos)

    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert "FLASHINFER_ULYSSES_PCIE_GID_INDICES is inconsistent" in decision.reason


def test_explicit_pcie_falls_back_when_selected_gids_do_not_match_override():
    topos = _pcie_mesh()
    selected = tuple(t.gid_index for t in topos)
    override = selected[:-1] + (99,)
    for topo in topos:
        topo.gid_indices_override = override

    decision = decide_ulysses_backend("pcie", topos)

    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert "selected GID indices" in decision.reason
    assert "FLASHINFER_ULYSSES_PCIE_GID_INDICES" in decision.reason


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda t: setattr(t[0], "pcie_error", "no mlx5"), "probe failed"),
    ],
)
def test_explicit_pcie_falls_back_to_all_p2p_on_rdma_probe_error(mutate, reason):
    topos = _pcie_mesh()
    mutate(topos)
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert reason in decision.reason


def test_explicit_pcie_route_hybrid_forces_hybrid():
    topos = _pcie_mesh()
    for topo in topos:
        topo.route = "hybrid"
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "hybrid"
    assert decision.pcie_plan.requested_route == "hybrid"
    assert "FLASHINFER_ULYSSES_PCIE_ROUTE=hybrid" in decision.reason


def test_explicit_pcie_route_hybrid_requires_numa_split():
    topos = _pcie_mesh()
    topos[7].numa_node = 0
    for topo in topos:
        topo.route = "hybrid"
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert "4+4" in decision.reason


def test_explicit_pcie_route_p2p_selects_all_p2p():
    topos = full_mesh(8)
    for topo in topos:
        topo.route = "p2p"
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert decision.pcie_plan.requested_route == "p2p"
    assert "FLASHINFER_ULYSSES_PCIE_ROUTE=p2p" in decision.reason


def _rdma_mesh(world_size):
    """A same-NUMA mesh with a distinct NIC and GID per rank."""
    topos = full_mesh(world_size)
    for r, topo in enumerate(topos):
        topo.numa_node = 0
        topo.nic_name = f"mlx5_{r}"
        topo.gid_index = r + 2
        topo.route = "rdma"
    return topos


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_explicit_pcie_route_rdma_plans_all_rdma(world_size):
    """Pure RDMA needs no NUMA split and works at every supported multi-rank
    world size."""
    topos = _rdma_mesh(world_size)
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "rdma"
    assert decision.pcie_plan.requested_route == "rdma"
    assert decision.pcie_plan.gid_indices == tuple(t.gid_index for t in topos)
    assert "all-RDMA" in decision.reason


def test_explicit_pcie_route_rdma_world_size_one_stays_identity():
    """One rank transports nothing; route=rdma must not arm RDMA semantics
    (batch=1, pitch limit) on the identity path."""
    topos = _rdma_mesh(1)
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"


def test_explicit_pcie_route_rdma_falls_back_without_nics():
    topos = full_mesh(4)
    for topo in topos:
        topo.route = "rdma"
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert decision.pcie_plan.requested_route == "rdma"
    assert "all-RDMA unavailable" in decision.reason


def test_explicit_pcie_route_rdma_rejects_duplicate_nics():
    topos = _rdma_mesh(4)
    topos[1].nic_name = topos[0].nic_name
    decision = decide_ulysses_backend("pcie", topos)
    assert decision.pcie_plan.transport == "p2p"
    assert "distinct NIC per rank" in decision.reason


def test_explicit_pcie_route_invalid_raises():
    topos = _pcie_mesh()
    for topo in topos:
        topo.route = "RDMA"
    with pytest.raises(
        UlyssesBackendError, match="invalid FLASHINFER_ULYSSES_PCIE_ROUTE"
    ):
        decide_ulysses_backend("pcie", topos)


@pytest.mark.parametrize("value", ["auto", "p2p", "rdma", "hybrid", "bogus"])
def test_route_env_is_recorded_verbatim(monkeypatch, value):
    """The probe records the raw value; validation is joint, in the decision,
    so every rank raises the same error on a bad setting."""
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_ROUTE", value)
    assert probe_ulysses_rank_topology(None, rank=0).route == value


def test_route_defaults_to_auto(monkeypatch):
    monkeypatch.delenv("FLASHINFER_ULYSSES_PCIE_ROUTE", raising=False)
    assert probe_ulysses_rank_topology(None, rank=0).route == "auto"


def test_nics_env_is_recorded_verbatim(monkeypatch):
    monkeypatch.setenv("FLASHINFER_ULYSSES_PCIE_NICS", "mlx5_1,mlx5_0")
    assert probe_ulysses_rank_topology(None, rank=0).nics == "mlx5_1,mlx5_0"
    monkeypatch.delenv("FLASHINFER_ULYSSES_PCIE_NICS", raising=False)
    assert probe_ulysses_rank_topology(None, rank=0).nics == ""


def test_explicit_pcie_falls_back_on_nics_disagreement():
    """A NIC list exported on some ranks only is caught as such, not as a
    duplicate NIC or silently divergent routing."""
    topos = _pcie_mesh()
    for topo in topos:
        topo.nics = ",".join(f"mlx5_{i}" for i in range(8))
    topos[3].nics = ""

    decision = decide_ulysses_backend("pcie", topos)

    assert decision.pcie_plan is not None
    assert decision.pcie_plan.transport == "p2p"
    assert "disagree on FLASHINFER_ULYSSES_PCIE_NICS" in decision.reason


def test_explicit_pcie_route_disagreement_raises():
    topos = _pcie_mesh()
    topos[0].route = "p2p"
    with pytest.raises(
        UlyssesBackendError, match="disagree on FLASHINFER_ULYSSES_PCIE_ROUTE"
    ):
        decide_ulysses_backend("pcie", topos)


def test_explicit_pcie_rejects_unsupported_world_size():
    with pytest.raises(UlyssesBackendError, match="supports world sizes"):
        decide_ulysses_backend("pcie", full_mesh(6))


def test_auto_does_not_select_experimental_pcie_without_the_opt_in():
    """Default auto is unchanged: PCIe is experimental, so it needs the opt-in.

    The reason still has to name the way in, or a machine whose only fast path
    is PCIe degrades to NCCL with nothing to go on.
    """
    decision = decide_ulysses_backend("auto", _pcie_mesh())
    assert decision.backend == "nccl"
    assert "no NVLink" in decision.reason
    assert "FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS" in decision.reason


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_auto_selects_pcie_with_the_opt_in(world_size):
    """With the opt-in, auto plans exactly what an explicit request would.

    Reaching PCIe through a different route must not reach a different route:
    the plan is compared against the explicit one rather than spot-checked.
    """
    mesh = _pcie_mesh(world_size=world_size)
    automatic = decide_ulysses_backend("auto", mesh, allow_experimental_auto=True)
    explicit = decide_ulysses_backend("pcie", mesh)
    assert automatic.backend == "pcie"
    assert automatic.pcie_plan == explicit.pcie_plan


def test_opt_in_does_not_make_auto_prefer_pcie_over_nvlink():
    """PCIe is a candidate only where NVLink is not; the opt-in does not reorder."""
    decision = decide_ulysses_backend(
        "auto", full_mesh(4), allow_experimental_auto=True
    )
    assert decision.backend == "nvlink"


@pytest.mark.parametrize("gate,expect_pcie_probe", [(False, False), (True, True)])
def test_auto_probes_the_pcie_side_only_when_it_may_use_it(
    gloo_pg, monkeypatch, gate, expect_pcie_probe
):
    """The opt-in has to reach the probe, not just the decision.

    NIC and NUMA come from the PCIe half of the probe, and the route planner
    needs them to reach the RDMA route -- without them it can only plan
    all-P2P, which at eight ranks is slower than the NCCL it would replace. So
    a gate that reached the decision but not the probe would look like it
    worked and quietly pick the wrong route. With the gate off nothing extra
    is read.
    """
    seen = {}

    def recording_probe(device, rank, *, probe_pcie=True):
        seen["probe_pcie"] = probe_pcie
        return _pcie_mesh()[0]

    monkeypatch.setattr(
        "flashinfer.comm.ulysses_topology.probe_ulysses_rank_topology",
        recording_probe,
    )
    monkeypatch.setenv(
        "FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", "1" if gate else "0"
    )
    resolve_ulysses_backend("auto", group=gloo_pg, device=torch.device("cpu"))
    assert seen["probe_pcie"] is expect_pcie_probe


def test_resolve_rejects_a_split_experimental_opt_in(gloo_pg, monkeypatch):
    """A group where only some ranks exported the variable must fail together.

    The opt-in is gathered with the backend request rather than read inside the
    decision, so a split group raises here instead of half the ranks planning
    PCIe while the others plan NCCL -- which would hang, not fail.
    """
    ulysses_topology = importlib.import_module("flashinfer.comm.ulysses_topology")
    monkeypatch.setattr(
        "flashinfer.comm.ulysses_topology.probe_ulysses_rank_topology",
        lambda device, rank, *, probe_pcie=True: _pcie_mesh()[0],
    )
    real_gather = ulysses_topology.dist.all_gather_object

    def split_gather(out, payload, group=None):
        real_gather(out, payload, group=group)
        # world_size is 1 under gloo_pg, so forge the disagreeing peer.
        if isinstance(payload, tuple) and len(payload) == 2:
            out.append((payload[0], not payload[1]))

    monkeypatch.setattr(ulysses_topology.dist, "all_gather_object", split_gather)
    with pytest.raises(ValueError, match="ALLOW_EXPERIMENTAL_AUTO_BACKENDS"):
        resolve_ulysses_backend("auto", group=gloo_pg, device=torch.device("cpu"))


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda t: t[1].peer_p2p.update({t[0].device_uuid: False}),
            "full-group CUDA P2P",
        ),
        (
            lambda t: t[4].peer_p2p.update({t[0].device_uuid: False}),
            "full-group CUDA P2P",
        ),
    ],
)
def test_forced_pcie_rejects_incomplete_route(mutate, match):
    topos = _pcie_mesh()
    mutate(topos)
    with pytest.raises(UlyssesBackendError, match=match):
        decide_ulysses_backend("pcie", topos)


# ---- resolve (collective wrapper) -------------------------------------------
# Single-process gloo group (the gloo_pg fixture in tests/comm/conftest.py): no
# GPU or NCCL needed, proves the forced-NVLink failure fires before any IPC
# allocation or JIT compilation.


def test_resolve_auto_world_size_1_no_ipc_jit(gloo_pg, monkeypatch):
    forbid_ipc_and_jit(monkeypatch)
    monkeypatch.setattr(
        "flashinfer.comm.ulysses_topology.probe_ulysses_rank_topology",
        lambda device, rank, *, probe_pcie=True: full_mesh(1)[0],
    )
    d = resolve_ulysses_backend("auto", group=gloo_pg, device=torch.device("cpu"))
    assert d.backend == "nccl"
    assert "world size 1" in d.reason


def test_resolve_forced_nvlink_fails_before_ipc_jit(gloo_pg, monkeypatch):
    forbid_ipc_and_jit(monkeypatch)
    monkeypatch.setattr(
        "flashinfer.comm.ulysses_topology.probe_ulysses_rank_topology",
        lambda device, rank, *, probe_pcie=True: full_mesh(1)[0],
    )
    with pytest.raises(UlyssesBackendError, match="world size 1"):
        resolve_ulysses_backend("nvlink", group=gloo_pg, device=torch.device("cpu"))


def test_resolve_invalid_backend(gloo_pg):
    with pytest.raises(ValueError, match="backend must be one of"):
        resolve_ulysses_backend("magic", group=gloo_pg)


def test_exports():
    assert comm.resolve_ulysses_backend is resolve_ulysses_backend
    assert comm.UlyssesBackendError is UlyssesBackendError


# ---- collective safety (2-rank gloo, timeout + terminate) --------------------
# Every rank must reach the same outcome (same exception class or same
# decision) within the time limit no matter which single rank misbehaves; a
# hung worker means a rank left the collective sequence early.


class _EvilBackend:
    """Non-string backend whose __str__ raises: resolve must never call it."""

    def __str__(self):
        raise RuntimeError("user __str__ must not be invoked before the gather")


def _resolve_case_worker(
    rank, world_size, init_method, backends, patch, marker_path, q
):
    mod = importlib.import_module("flashinfer.comm.ulysses_topology")

    def mesh_probe(device, r, *, probe_pcie=True):
        return full_mesh(world_size)[r]

    if patch == "nvlink_pair_missing":

        def broken_probe(device, r, *, probe_pcie=True):
            topos = full_mesh(world_size)
            topos[1].peer_nvlink[topos[0].device_uuid] = False
            return topos[r]

        mod.probe_ulysses_rank_topology = broken_probe
    elif patch == "probe_raises_rank0":
        if rank == 0:

            def raising_probe(device, r, *, probe_pcie=True):
                raise RuntimeError("probe exploded")

            mod.probe_ulysses_rank_topology = raising_probe
        else:
            mod.probe_ulysses_rank_topology = mesh_probe
    elif patch == "decide_raises_rank1":
        mod.probe_ulysses_rank_topology = mesh_probe
        if rank == 1:

            def raising_decide(*args, **kwargs):
                raise RuntimeError("decision exploded")

            mod.decide_ulysses_backend = raising_decide
    elif patch == "decide_backend_error_under_auto":
        # buggy decision layer raising the forced-only exception under auto
        mod.probe_ulysses_rank_topology = mesh_probe

        def bogus_forced_raise(*args, **kwargs):
            raise mod.UlyssesBackendError("bogus forced error under auto")

        mod.decide_ulysses_backend = bogus_forced_raise
    elif patch == "decide_returns_nccl_under_forced":
        # buggy decision layer returning NCCL although nvlink was forced
        mod.probe_ulysses_rank_topology = mesh_probe
        mod.decide_ulysses_backend = lambda *a, **k: mod.UlyssesBackendDecision(
            "nccl", "buggy decision ignored the forced backend"
        )
    elif patch == "probe_marker":

        def marker_probe(device, r, *, probe_pcie=True):
            with open(marker_path, "w") as f:
                f.write(f"probe touched by rank {r}")
            return mesh_probe(device, r)

        mod.probe_ulysses_rank_topology = marker_probe
    elif patch == "mesh":
        mod.probe_ulysses_rank_topology = mesh_probe

    backend = backends[rank]
    if backend == "__EVIL__":
        backend = _EvilBackend()

    # Compute the outcome, then finish a clean teardown, and only report to
    # the parent as the last step: a worker that hangs or crashes in teardown
    # must be observable (missing message / nonzero exitcode), not masked by
    # an early q.put.
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        try:
            d = mod.resolve_ulysses_backend(backend)
            outcome = ("ok", (d.backend, d.reason))
        except mod.UlyssesBackendError as e:
            outcome = ("UlyssesBackendError", str(e))
        except ValueError as e:
            outcome = ("ValueError", str(e))
        except Exception as e:  # noqa: BLE001
            outcome = (type(e).__name__, str(e))
        finally:
            dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001 — process-group setup/teardown failure
        outcome = ("pg-error", str(e))
    q.put((rank, outcome))


def _run_resolve_case(backends, patch=None, marker_path=None, timeout=120):
    """Run one resolve scenario across len(backends) gloo ranks.

    Asserts every worker reports exactly once, exits *naturally* with
    exitcode 0 (terminate/kill in the finally block is cleanup for failures,
    not a pass condition), and that all ranks produced the *identical*
    outcome. Returns that single common outcome.
    """
    import os
    import sys

    # spawn starts fresh interpreters that need to re-import this module by its
    # dotted name; ensure the repo root is on sys.path so 'tests.comm' is
    # findable (bare `pytest` does not add it, unlike `python -m pytest`).
    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    world_size = len(backends)
    ctx = std_mp.get_context("spawn")
    q = ctx.Queue()
    with file_rendezvous() as init_method:
        procs = [
            ctx.Process(
                target=_resolve_case_worker,
                args=(r, world_size, init_method, backends, patch, marker_path, q),
            )
            for r in range(world_size)
        ]
        results = {}
        try:
            for p in procs:
                p.start()
            deadline = time.time() + timeout
            while len(results) < world_size and time.time() < deadline:
                try:
                    rank, outcome = q.get(timeout=1)
                    results[rank] = outcome
                except queue_mod.Empty:
                    pass
            for p in procs:
                p.join(timeout=max(1.0, deadline - time.time()))
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=10)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=10)

        assert len(results) == world_size, (
            f"only ranks {sorted(results)} reported within {timeout}s "
            f"(likely a rank left the collective sequence early or hung in "
            f"teardown); results so far: {results}"
        )
        exitcodes = [p.exitcode for p in procs]
        assert all(code == 0 for code in exitcodes), (
            f"workers must exit naturally with code 0, got {exitcodes} (results: {results})"
        )
        outcomes = set(results.values())
        assert len(outcomes) == 1, f"ranks disagree on the outcome: {results}"
        return next(iter(outcomes))


def test_resolve_2rank_invalid_backend_one_rank():
    kind, payload = _run_resolve_case(["magic", "auto"])
    assert kind == "ValueError"
    assert "invalid request" in payload


def test_resolve_2rank_invalid_backend_type_with_raising_str():
    # rank 0 passes a non-string object whose __str__ raises; resolve must not
    # invoke it, and both ranks must jointly reject the request by type name
    kind, payload = _run_resolve_case(["__EVIL__", "auto"])
    assert kind == "ValueError"
    assert "invalid request" in payload and "_EvilBackend" in payload


def test_resolve_2rank_inconsistent_requests():
    kind, payload = _run_resolve_case(["nvlink", "auto"], patch="mesh")
    assert kind == "ValueError"
    assert "inconsistent backend requests" in payload


def test_resolve_2rank_forced_nvlink_unsatisfied():
    kind, payload = _run_resolve_case(["nvlink", "nvlink"], patch="nvlink_pair_missing")
    assert kind == "UlyssesBackendError"
    assert "no NVLink" in payload


def test_resolve_2rank_probe_raises_one_rank():
    kind, (backend, reason) = _run_resolve_case(
        ["auto", "auto"], patch="probe_raises_rank0"
    )
    assert kind == "ok"
    assert backend == "nccl"
    assert "rank 0" in reason and "probe exploded" in reason


def test_resolve_2rank_decision_raises_one_rank():
    kind, (backend, reason) = _run_resolve_case(
        ["auto", "auto"], patch="decide_raises_rank1"
    )
    assert kind == "ok"
    assert backend == "nccl"
    assert "decision failed on rank(s)" in reason and "decision exploded" in reason


def test_resolve_2rank_auto_never_raises_on_backend_error():
    # invariant: under auto, even the forced-only exception class coming out of
    # a buggy decision layer degrades to a group-wide NCCL fallback
    kind, (backend, reason) = _run_resolve_case(
        ["auto", "auto"], patch="decide_backend_error_under_auto"
    )
    assert kind == "ok"
    assert backend == "nccl"
    assert "bogus forced error under auto" in reason


def test_resolve_2rank_forced_nvlink_never_silently_downgrades():
    # invariant: under forced nvlink, a unanimous ("ok", "nccl", ...) decision
    # must still raise on every rank, never silently violate the request
    kind, payload = _run_resolve_case(
        ["nvlink", "nvlink"], patch="decide_returns_nccl_under_forced"
    )
    assert kind == "UlyssesBackendError"
    assert "refusing to silently violate" in payload


def test_resolve_2rank_explicit_nccl_skips_probe(tmp_path):
    marker = str(tmp_path / "probe_touched")
    kind, payload = _run_resolve_case(
        ["nccl", "nccl"], patch="probe_marker", marker_path=marker
    )
    assert kind == "ok"
    assert payload[0] == "nccl" and "requested" in payload[1]
    assert not os.path.exists(marker), "explicit NCCL must not touch the probe"


def test_resolve_2rank_auto_full_mesh_selects_nvlink():
    kind, payload = _run_resolve_case(["auto", "auto"], patch="mesh")
    assert kind == "ok"
    assert payload[0] == "nvlink"


# ---- probe device handling ---------------------------------------------------


def test_probe_cpu_device_records_error():
    t = probe_ulysses_rank_topology(torch.device("cpu"), 0)
    assert t.probe_error is not None
    assert "CUDA device" in t.probe_error


@pytest.mark.gpu_resources(count=2)
def test_probe_default_device_uses_current():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >= 2 GPUs")
    prev = torch.cuda.current_device()
    try:
        torch.cuda.set_device(1)
        # device=None and bare torch.device("cuda") must mean the *current*
        # device, not GPU 0
        assert probe_ulysses_rank_topology(None, 0).device_index == 1
        assert probe_ulysses_rank_topology(torch.device("cuda"), 0).device_index == 1
    finally:
        torch.cuda.set_device(prev)


# ---- real-machine probe ------------------------------------------------------


@pytest.mark.gpu_resources(count=2)
def test_probe_real_topology_two_gpus():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >= 2 GPUs")
    topos = []
    for r, dev in enumerate([0, 1]):
        t = probe_ulysses_rank_topology(torch.device("cuda", dev), r)
        assert t.probe_error is None, t.probe_error
        assert t.device_uuid.startswith("GPU-")
        assert t.pci_bus_id
        topos.append(t)
    d = decide_ulysses_backend("auto", topos)
    # Expectation depends on the actual machine: NVLink only if both concrete
    # pair directions are P2P-reachable *and* NVML reports pair-wise NVLink.
    pair_ok = all(
        t.peer_p2p.get(o.device_uuid) and t.peer_nvlink.get(o.device_uuid)
        for t, o in [(topos[0], topos[1]), (topos[1], topos[0])]
    )
    assert d.backend == ("nvlink" if pair_ok else "nccl"), d.reason
