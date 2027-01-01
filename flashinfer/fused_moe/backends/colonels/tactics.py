from dataclasses import asdict, dataclass
from functools import cache

from .catalog import (
    FUSED_MOE_VARIANTS,
    GEMV_UP_TILES,
    GEMV_DOWN_TILES,
    SM90_GEMM_STAGES,
    _sm90_gemm_fits,
    get_fused_moe_configs,
    kernel_config_permutations,
    supports_shape,
)


@dataclass(frozen=True)
class ColonelsTactic:
    """One fused MoE launch configuration, independent of model dimensions."""

    variant: str = "bf16_sm100_persistent"
    block_m: int = 64
    block_n: int = 64
    warp_n: int = 4
    stages: int = 4
    clusters: int = 1
    red_store: bool = False
    cluster_fallback: bool = False
    weight_eviction: bool = False
    epilogue_warps: int = 4
    # GEMV tiles are [block_n, up_block_k] and [block_k, down_block_n].
    block_k: int = 64
    up_block_k: int = 128
    down_block_n: int = 64

    def __post_init__(self):
        if self.variant not in FUSED_MOE_VARIANTS:
            raise ValueError(f"Unknown Colonels variant: {self.variant}")
        for name in (
            "block_m",
            "warp_n",
            "stages",
            "clusters",
            "epilogue_warps",
            "block_k",
            "up_block_k",
            "down_block_n",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.block_n) is not int or self.block_n < (
            0 if "gmem" in self.variant else 1
        ):
            raise ValueError("Invalid block_n")
        for name in ("red_store", "cluster_fallback", "weight_eviction"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")

    def kernel_config(self):
        result = asdict(self)
        result.pop("variant")
        result.update(
            sm100=self.variant.startswith("bf16_sm100"),
            gmem="gmem" in self.variant,
            gemv=self.variant == "bf16_gemv",
            persistent=self.variant.endswith("persistent"),
        )
        return result

    @property
    def is_paired(self):
        return (
            self.variant == "bf16_sm100_persistent"
            and self.block_m in (8, 64, 128)
            and self.clusters == 2
        )

    def supports_shape(self, hidden_size, intermediate_size, gated):
        if self.is_paired and (intermediate_size < 512 or intermediate_size % 128):
            return False
        n = intermediate_size * (2 if gated else 1)
        fp8 = self.variant.startswith("w8a8")
        alignment = 256 if fp8 else 64 if self.variant == "bf16_gemv" else 128
        n_alignment = (
            16
            if self.variant == "bf16_gemv"
            else 128
            if self.variant.startswith("bf16_sm100")
            else 256
        )
        return (
            hidden_size > 0
            and intermediate_size > 0
            and hidden_size % alignment == 0
            and n % n_alignment == 0
            and (
                self.variant != "bf16_gemv"
                or self.down_block_n <= max(64, intermediate_size)
            )
            and supports_shape(
                self.kernel_config(), hidden_size, n, fp8=fp8, gated=gated
            )
        )

    def compilation_parameters(self, *, gated=True):
        if self.variant == "bf16_gemv":
            return (
                ("UP_TILES", GEMV_UP_TILES),
                ("DOWN_TILES", GEMV_DOWN_TILES),
                ("WN", self.warp_n),
                ("STAGES", self.stages),
            )
        values = dict(
            BM=self.block_m,
            BN=self.block_n,
            WN=self.warp_n,
            CLUSTERS=self.clusters,
            RED_STORE=int(self.red_store),
            WEIGHT_EVICTION=int(self.weight_eviction),
            EPILOGUE_WARPS=self.epilogue_warps,
        )
        if not self.variant.startswith("bf16_sm100"):
            config = self.kernel_config()
            # Direct launches can request a depth outside the tuning catalogue.
            depths = (
                SM90_GEMM_STAGES if self.stages in SM90_GEMM_STAGES else (self.stages,)
            )
            values["STAGES"] = tuple(
                depth
                for depth in depths
                if _sm90_gemm_fits(
                    {**config, "stages": depth},
                    fp8=self.variant.startswith("w8a8"),
                    gated=gated,
                )
            )
        return tuple(sorted(values.items()))


def _variant(config, arch, fp8):
    if fp8:
        name = "w8a8"
    elif arch == 90:
        name = "bf16"
    else:
        name = "bf16_sm100"
        if config.get("gmem"):
            name += "_gmem"
    return name + ("_persistent" if config.get("persistent") else "")


@cache
def get_colonels_tactics(arch, *, fp8=False, activation=None):
    """Enumerate tactics for an architecture and activation (default SwiGLU)."""
    from ...api import SwiGLU

    configs = get_fused_moe_configs(
        arch, "fp8" if fp8 else "bf16", SwiGLU() if activation is None else activation
    )
    fields = ColonelsTactic.__dataclass_fields__
    tactics = [
        ColonelsTactic(
            variant=_variant(c, arch, fp8),
            **{k: v for k, v in c.items() if k in fields},
        )
        for c in configs
    ]
    if not fp8:
        tactics += [
            ColonelsTactic(variant="bf16_gemv", weight_eviction=evict, **c)
            for c in kernel_config_permutations("bf16_gemv")
            for evict in (False, True)
        ]
    return tuple(tactics)
