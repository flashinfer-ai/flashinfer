"""Explicit code-generation options for SM120 Split-MegaMoE.

The benchmark CLI historically selected a few compile-time experiments via
environment variables.  Production callers should construct this immutable
object instead: it makes the CuTe DSL specialization inputs visible and gives
frameworks a deterministic value to include in their compiled-kernel cache.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from typing import Any, Dict, Optional


def _read_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in ("1", "true", "on"):
        return True
    if normalized in ("0", "false", "off"):
        return False
    raise ValueError(f"{name} must be a boolean value, got {value!r}")


def _read_optional_int(name: str) -> Optional[int]:
    value = os.environ.get(name)
    return None if value is None else int(value)


@dataclass(frozen=True)
class Sm120JitConfig:
    """All non-shape options that specialize generated SM120 device code."""

    # None selects the evidence-qualified production policy; explicit booleans
    # remain available for controlled ablation and rollback. Compile specs
    # always resolve this to a bool before creating a cache key.
    fc1_utility_postprocess: Optional[bool] = None
    weight_eviction_policy: Optional[str] = field(default=None, kw_only=True)
    activation_eviction_policy: Optional[str] = field(default=None, kw_only=True)
    k1_ready_major: bool = True
    k2_token_stripe: int = 2
    fc2_ready_bundle_k_tiles: int = 12
    fc2_packed_store: Optional[bool] = None
    num_ab_stages_override: Optional[int] = None
    enable_globaltimer: bool = False
    enable_k2_tile_trace: bool = False
    # Main-loop options (bitmask, 0 = unchanged code; env
    # MEGA_SPLIT_MAINLOOP_OPT). Bits 1-32 act on N128 K1/K2 kernels only;
    # decode tiles (N16/N32/N64) ignore them. Bit 64 acts on any K1 with the
    # ready queue. None selects the policy
    # (heuristic.select_mainloop_opt); compile specs always resolve it.
    #   1: partial N128 token tiles skip their empty 32-token chunks (N32/N64
    #      main-loop variants; with bits 4/8 an empty token half only waits);
    #   4: K1 dual-N64 compute groups (8 compute warps, two per SMSP);
    #   8: K2 dual-N64 compute groups (8 compute warps, two per SMSP);
    #  16: K1 weight (A) pipeline deeper than the token (B) pipeline;
    #  32: K2 output tile staged in SMEM, stored as whole 128-byte token rows;
    #  64: expert-grouped K1 publish: an expert with several token tiles has
    #      them published in groups of 4 (M-tile major / token-tile minor) so
    #      the CTAs claiming consecutive queue positions read each FC1 weight
    #      tile together; under evict_first those experts' weight tiles load
    #      with the normal L2 policy (K1 FC1 and K2). Single-tile experts keep
    #      the per-tile publish and policy.
    mainloop_opt: Optional[int] = None

    def __post_init__(self) -> None:
        if self.weight_eviction_policy not in (None, "default", "evict_first"):
            raise ValueError("weight_eviction_policy must be auto/default/evict_first")
        if self.activation_eviction_policy not in (None, "default", "evict_last"):
            raise ValueError("activation_eviction_policy must be auto/default/evict_last")
        if self.fc1_utility_postprocess is not None and type(self.fc1_utility_postprocess) is not bool:
            raise ValueError("fc1_utility_postprocess must be None (auto), True or False")
        if self.mainloop_opt is not None and (
            type(self.mainloop_opt) is not int or not 0 <= self.mainloop_opt <= 127
        ):
            raise ValueError("mainloop_opt must be a bitmask in [0, 127]")
        if self.k2_token_stripe <= 0:
            raise ValueError("k2_token_stripe must be positive")
        if self.fc2_ready_bundle_k_tiles <= 0:
            raise ValueError("fc2_ready_bundle_k_tiles must be positive")
        if (
            self.num_ab_stages_override is not None
            and self.num_ab_stages_override <= 0
        ):
            raise ValueError("num_ab_stages_override must be positive")

    @classmethod
    def from_environment(cls) -> "Sm120JitConfig":
        """Parse legacy benchmark environment variables exactly once."""

        enable_k2_tile_trace = _read_bool("MEGA_SPLIT_K2_TILE_TRACE", False)
        return cls(
            weight_eviction_policy=os.environ.get("MEGA_WEIGHT_EVICTION_POLICY"),
            activation_eviction_policy=os.environ.get("MEGA_ACTIVATION_EVICTION_POLICY"),
            fc1_utility_postprocess=(_read_bool("MEGA_FC1_UTILITY_POSTPROCESS", False)
                                     if "MEGA_FC1_UTILITY_POSTPROCESS" in os.environ else None),
            k1_ready_major=_read_bool("MEGA_K1_READY_MAJOR", True),
            k2_token_stripe=int(os.environ.get("MEGA_K2_TOKEN_STRIPE", "2")),
            fc2_ready_bundle_k_tiles=int(
                os.environ.get("MEGA_FC2_READY_BUNDLE_K_TILES", "12")
            ),
            fc2_packed_store=(
                _read_bool("MEGA_FC2_PACKED_STORE", True)
                if "MEGA_FC2_PACKED_STORE" in os.environ
                else None
            ),
            num_ab_stages_override=_read_optional_int("MEGA_NUM_AB_STAGES"),
            enable_globaltimer=(
                _read_bool("MEGA_SPLIT_GLOBALTIMER", False)
                or enable_k2_tile_trace
            ),
            enable_k2_tile_trace=enable_k2_tile_trace,
            mainloop_opt=_read_optional_int("MEGA_SPLIT_MAINLOOP_OPT"),
        )

    def canonical_dict(self) -> Dict[str, Any]:
        """Return the JSON-safe representation used by the cache key."""

        return asdict(self)


__all__ = ["Sm120JitConfig"]
