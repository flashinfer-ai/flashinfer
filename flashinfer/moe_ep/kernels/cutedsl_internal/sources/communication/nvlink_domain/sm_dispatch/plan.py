# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cluster-role split and placement of the SM-specialized Rubin dgrad dispatch.

Persistent clusters of role index ``[0, K)`` prefer dFC2 work and never dispatch; role indices ``[K, N)`` run dFC1
only and their transfer warps pull the rank's whole dispatch. ``N`` is the launch's persistent 2-CTA cluster count
(``HardwareInfo().get_max_active_clusters(2)``).

Choosing ``K`` (``SmDispatchRolePlan.build``): ``dfc2_role_clusters`` is a tunable knob for
``dispatch_mode="sm_specialized"``. An explicit value is
clamped into ``[ceil(N / 3), N - 1]``; omitting it falls back to ``N // 2``.

Role placement (``SmDispatchRolePlan.role_index_device`` / ``role_index_host``): a permutation of ``[0, N)`` over the
grid-z cluster index ``z``: a dFC1-role cluster gets ``K`` plus the number of dFC1-role clusters below it, any other
cluster ``z`` minus that number (the order inside a role follows ``z``; the dispatch pull partition needs the
bijection). Which ``D = N - K`` clusters take the dFC1 role:

* locality-domain parity map (a device with 2 locality domains): the dFC1 role fills one locality domain (even ``z``).
  ``D <= N_even``: ``D`` of the even ``z`` spread evenly along ``z`` (stride rule ``(i * D) % N_even < D``), the
  leftover even ``z`` take the dFC2 role; ``D > N_even``: every even ``z`` plus ``D - N_even`` odd ``z`` spread
  evenly. The set is folded into compile-time 32-bit mask words; the device index is a population count over them.
* stride map (any other domain count): ``z`` has the dFC1 role iff ``(z * D) % N < D``, spread evenly over the grid.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


def _query_locality_domain_count(ordinal: int) -> int:
    import ctypes

    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 1
    if cu.cuInit(0) != 0:
        return 1
    device = ctypes.c_int()
    if cu.cuDeviceGet(ctypes.byref(device), ordinal) != 0:
        return 1
    value = ctypes.c_int(0)
    if cu.cuDeviceGetAttribute(ctypes.byref(value), 149, device) != 0:  # CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT
        return 1
    return max(1, value.value)


@dataclass(frozen=True)
class SmDispatchRolePlan:
    """Host-resolved role split and cluster-placement map for the SM-specialized dispatch."""

    launch_clusters: int
    dfc2_role_clusters: int
    source: str = "requested"
    role_mask: Optional[tuple] = None

    @staticmethod
    def cluster_range(launch_clusters: int) -> Tuple[int, int]:
        """Valid dFC2-role cluster counts ``[ceil(N / 3), N - 1]`` (``N`` >= 2)."""
        return max(1, -(-launch_clusters // 3)), launch_clusters - 1

    @classmethod
    def clamp(cls, role_clusters: int, launch_clusters: int) -> int:
        if type(role_clusters) is not int:
            raise TypeError(f"dfc2_role_clusters must be int, got {type(role_clusters).__name__}")
        lo, hi = cls.cluster_range(launch_clusters)
        return max(lo, min(hi, role_clusters))

    @classmethod
    def default_role_clusters(cls, launch_clusters: int) -> int:
        """Fallback dFC2-role cluster count ``N // 2`` (clamped into ``[ceil(N / 3), N - 1]``) when omitted.

        ``dfc2_role_clusters`` is workload-dependent and should be tuned per model / EP / dedup mode; the kernel avoids
        fitted performance constants and falls back to an even split when omitted.
        """
        return cls.clamp(launch_clusters // 2, launch_clusters)

    @staticmethod
    def locality_domain_count() -> int:
        """Locality domains of the current CUDA device (driver attribute; 1 when unavailable). Host."""
        ordinal = 0
        try:
            import torch

            if torch.cuda.is_available():
                ordinal = torch.cuda.current_device()
        except ImportError:
            pass
        return _query_locality_domain_count(ordinal)

    @staticmethod
    def _spread(members: list, count: int) -> list:
        """``count`` entries of ``members`` spread evenly along it (stride rule ``(i * count) % P < count``)."""
        size = len(members)
        return [members[i] for i in range(size) if (i * count) % size < count]

    @classmethod
    def parity_members(cls, launch_clusters: int, role_clusters: int) -> list:
        """Sorted grid-z indices of the ``N - K`` dFC1-role clusters of the locality-domain parity map."""
        d = launch_clusters - role_clusters
        even, odd = list(range(0, launch_clusters, 2)), list(range(1, launch_clusters, 2))
        members = cls._spread(even, d) if d <= len(even) else even + cls._spread(odd, d - len(even))
        return sorted(members)

    @classmethod
    def parity_mask(cls, launch_clusters: int, role_clusters: int, domains: int) -> Optional[tuple]:
        """Compile-time role mask (Int32 words, bit ``z`` set = dFC1 role) of the locality-domain parity map, or None
        (the stride map) unless the device has 2 locality domains."""
        # TODO(locality-domain): the parity map relies on the observed default placement (cluster z -> TPC
        # (z + 92) mod 106, locality domain == z % 2), not guaranteed by an API. Once the driver accepts
        # CU_LAUNCH_ATTRIBUTE_LOCALITY_DOMAIN_DISTRIBUTE (CUDA 13.7+) and CuTe DSL exposes it in LaunchConfig, launch
        # with it so z < N/2 -> domain 0 is an API contract. Reading %locality_domain_id in-kernel alone is not
        # enough because runtime role ranking adds significant overhead.
        if domains != 2 or not 0 < role_clusters < launch_clusters:
            return None
        words = [0] * ((launch_clusters + 31) // 32)
        for z in cls.parity_members(launch_clusters, role_clusters):
            words[z >> 5] |= 1 << (z & 31)
        return tuple(w - (1 << 32) if w >= 1 << 31 else w for w in words)  # Int32 immediates

    @classmethod
    def resolve_role_clusters(cls, launch_clusters: int, *, requested: Optional[int] = None) -> Tuple[int, str]:
        """``(K, source)``: ``requested`` clamped into ``[ceil(N / 3), N - 1]`` (``"requested"`` or
        ``"requested <value>, clamped"``), else the ``N // 2`` fallback (``"default"``)."""
        if requested is not None:
            k = cls.clamp(requested, launch_clusters)
            return k, "requested" if k == requested else f"requested {requested}, clamped"
        return cls.default_role_clusters(launch_clusters), "default"

    @classmethod
    def build(
        cls,
        launch_clusters: int,
        *,
        requested: Optional[int] = None,
        domains: Optional[int] = None,
    ) -> "SmDispatchRolePlan":
        """Resolve ``K`` and build the compile-time role mask for ``launch_clusters`` persistent clusters."""
        role_clusters, source = cls.resolve_role_clusters(launch_clusters, requested=requested)
        domain_count = cls.locality_domain_count() if domains is None else domains
        role_mask = cls.parity_mask(launch_clusters, role_clusters, domain_count)
        return cls(
            launch_clusters=launch_clusters,
            dfc2_role_clusters=role_clusters,
            source=source,
            role_mask=role_mask,
        )

    def role_index_host(self, cluster_idx: int) -> int:
        """Host mirror of ``role_index_device`` (tests, logs)."""
        z, n, k = cluster_idx, self.launch_clusters, self.dfc2_role_clusters
        if self.role_mask is None:
            d = n - k
            below = ((z - 1) * d + n) // n
            return k + below if (z * d) % n < d else z - below
        bits = [(self.role_mask[i >> 5] >> (i & 31)) & 1 for i in range(n)]
        below = sum(bits[:z])
        return k + below if bits[z] else z - below

    def role_count_device(self):
        """Device value of ``K`` (the number of dFC2-role persistent clusters). Compile-time."""
        from cutlass.cutlass_dsl import Int32

        return Int32(self.dfc2_role_clusters)

    def role_index_device(self, cluster_idx):
        """Device role index of persistent cluster ``cluster_idx`` (grid z): dFC2 role iff below
        ``role_count_device()``; a permutation of ``[0, launch_clusters)`` (module docstring). ``launch_clusters`` and
        ``role_mask`` are compile-time: the index is recomputed from immediates at each use."""
        import cutlass
        import cutlass.cute as cute
        from cutlass.cutlass_dsl import Int32

        z = Int32(cluster_idx)
        k = self.role_count_device()
        if self.role_mask is None:
            n = Int32(self.launch_clusters)
            d = n - k
            dfc1_below = ((z - Int32(1)) * d + n) // n
            return Int32(cutlass.select_((z * d) % n < d, k + dfc1_below, z - dfc1_below))
        bit = z & Int32(31)
        word_idx = z >> Int32(5)
        word = Int32(self.role_mask[0])
        for j in range(1, len(self.role_mask)):
            word = Int32(cutlass.select_(word_idx == Int32(j), Int32(self.role_mask[j]), word))
        dfc1_below = Int32(cute.arch.popc(word & ~(Int32(-1) << bit)))
        for j in range(1, len(self.role_mask)):  # whole words below z
            dfc1_below = dfc1_below + Int32(
                cutlass.select_(
                    word_idx >= Int32(j),
                    Int32(bin(self.role_mask[j - 1] & 0xFFFFFFFF).count("1")),
                    Int32(0),
                )
            )
        member = ((word >> bit) & Int32(1)) != Int32(0)
        return Int32(cutlass.select_(member, k + dfc1_below, z - dfc1_below))


__all__ = ["SmDispatchRolePlan"]
