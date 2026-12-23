from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ...api import ActivationConfig


FUSED_MOE_VARIANTS = (
    "bf16",
    "bf16_persistent",
    "w8a8",
    "w8a8_persistent",
    "bf16_gemv",
    "bf16_sm100_persistent",
    "bf16_sm100_gmem_persistent",
)

GEMV_MAX_BATCH_SIZE = 16
SM90_MAX_SMEM = 227 * 1024
SM90_GEMM_STAGES = (2, 3, 4, 5)

# The two projections are compiled independently and paired at launch.
GEMV_UP_TILES = (
    (64, 64),
    (32, 128),
    (64, 128),
    (16, 256),
    (32, 256),
    (64, 256),
    (16, 512),
    (32, 512),
)
GEMV_DOWN_TILES = (
    (32, 64),
    (64, 64),
    (128, 64),
    (16, 128),
    (32, 128),
    (64, 128),
    (16, 256),
    (32, 256),
)


KernelArgs = dict[str, int | bool]


def _sm90_gemm_fits(
    config: KernelArgs, *, fp8: bool, gated: bool, k: int | None = None
) -> bool:
    bm = config["block_m"]
    tile_n = config["block_n"] * config["warp_n"]
    stages = config["stages"]
    persistent = config["persistent"]
    bk = 128 if fp8 else 64

    # Persistent kernels must consume a DOWN stage before reusing routing weights.
    # At catalogue creation use the smallest legal K, since FP8 scales grow with K.
    min_k = 2 * bk * (stages + 1 if persistent else 1)
    if k is None:
        k = min_k
    elif k < min_k:
        return False

    # Match the SM90 launchers' single-buffer fallback. UP and DOWN overlap
    # in shared memory, and both BF16 and FP8 stage 128 bytes per K tile row.
    up_factor = 2 if gated else 1
    weights = stages * tile_n * 128 * 2 // up_factor
    up = stages * bm * 128
    down = bm * (tile_n // up_factor) * (1 if fp8 else 2)
    down += bm * (2 * bk + 8) * 2  # padded BF16 output
    prefix = (2 * stages + persistent) * 8 + bm * 4  # barriers and routing weights
    if fp8:
        up_scales = (bm + tile_n // 128) * (k // 128) * 4
        down_scales = (tile_n // 256) * (k // 128) * 4
        if persistent:
            prefix += 8 + up_scales  # topk_scales is 16-byte aligned
            down += max(down_scales, bm * 4)
        else:
            prefix += down_scales
            up += up_scales

    overlay = (prefix + 1023) // 1024 * 1024
    return overlay + weights + max(up, down) <= SM90_MAX_SMEM


def get_fused_moe_configs(
    arch: Literal[90, 103],
    dtype: Literal["bf16", "fp8"],
    activation: ActivationConfig,
) -> list[KernelArgs]:
    """Return configs for ``fused_moe_bf16`` or ``fused_moe_w8a8``.

    ``arch`` is the SM version (90 or 103); ``fp8`` denotes W8A8
    e4m3 with 128x128 block scaling. Activations use the shared ``SwiGLU()``,
    ``ReLU2()``, or ``ClampedReLU2(limit=...)`` configs. Unsupported activation
    semantics raise NotImplementedError. Supported activations with no kernel
    for the architecture/dtype return an empty list; unknown architectures or
    dtypes raise ValueError.

    Pass each dictionary directly as the wrapper's ``config`` argument. It
    includes the flags selecting persistent, SM100, SMEM/GMEM variants.
    GEMV uses a separate wrapper and routing inputs, so it is not included.
    Enumeration does not compile kernels or inspect the current GPU. On SM90
    it starts at two stages and excludes tiles that exceed shared memory
    even at the smallest legal K.
    Shape and resource checks still apply before launch. GMEM also needs a
    scratchpad supplied to the wrapper.
    """
    # The shared API imports ColonelsTactic, which imports this catalogue.
    from .activations import activation_kind

    if arch not in (90, 103):
        raise ValueError(f"Unsupported architecture {arch!r}; expected 90 or 103")
    if dtype not in ("bf16", "fp8"):
        raise ValueError(f"Unknown dtype {dtype!r}; expected 'bf16' or 'fp8'")
    kind = activation_kind(activation)
    gated = activation.is_gated
    kernels: tuple[str, ...]
    if dtype == "fp8":
        kernels = ("w8a8", "w8a8_persistent") if arch == 90 and gated else ()
    elif arch == 90:
        kernels = ("bf16", "bf16_persistent")
    else:
        kernels = tuple(
            kernel for kernel in FUSED_MOE_VARIANTS if kernel.startswith("bf16_sm100")
        )
    configs: list[KernelArgs] = []
    for kernel in kernels:
        flags: KernelArgs = {"persistent": kernel.endswith("_persistent")}
        if dtype == "bf16":
            flags.update(
                sm100=arch == 103,
                gmem="gmem" in kernel,
                gated=gated,
            )
            flags["activation"] = kind
        configs.extend(
            {**args, **flags} for args in _kernel_arg_permutations(kernel, gated=gated)
        )
    if arch == 90:
        configs = [
            c for c in configs if _sm90_gemm_fits(c, fp8=dtype == "fp8", gated=gated)
        ]
    return configs


def kernel_config_permutations(
    kernel: str, *, include_stages: bool = True
) -> list[KernelArgs]:
    """Enumerate tuning parameters; SM100 source generation omits runtime stages."""
    if kernel not in FUSED_MOE_VARIANTS:
        raise ValueError(f"Unknown fused MoE kernel: {kernel}")
    if kernel == "bf16_gemv":
        return [
            {
                "block_n": bn,
                "warp_n": 4,
                "block_k": bk,
                "up_block_k": up_bk,
                "down_block_n": down_bn,
                "stages": 2,
            }
            for (bn, up_bk), (bk, down_bn) in product(GEMV_UP_TILES, GEMV_DOWN_TILES)
        ]

    sm100 = kernel.startswith("bf16_sm100")
    gmem = "gmem" in kernel
    block_ms: tuple[int, ...]
    if sm100:
        tiles = [(0, 4)] if gmem else [(64, 4), (128, 4), (256, 4)]
        block_ms = (8, 64, 128, 256)
    else:
        persistent = kernel.endswith("_persistent")
        tiles = [(32, 8), (64, 8)] if persistent else [(32, 8), (64, 8), (64, 4)]
        block_ms = tuple(range(16, 129, 16) if persistent else range(8, 129, 8))

    default_stages = range(1, 6) if sm100 else SM90_GEMM_STAGES
    stages_by_m = {8: range(1, 7), 256: range(1, 8)} if sm100 else {}
    configs: list[KernelArgs] = [
        {
            "block_m": bm,
            "block_n": bn,
            "warp_n": wn,
            **({"stages": stages} if include_stages else {}),
        }
        for (bn, wn), bm in product(tiles, block_ms)
        # On Hopper, keep the eight-warp 256-column tile for larger blocks.
        if sm100 or wn != 4 or bm <= 32
        for stages in (stages_by_m.get(bm, default_stages) if include_stages else (1,))
    ]
    if kernel == "w8a8_persistent" or sm100:
        configs = [
            {**config, "red_store": red_store}
            for config, red_store in product(configs, (False, True))
            if not gmem or config.get("stages", 1) <= 6 or red_store
        ]
    if sm100 and not gmem:
        configs = [
            {**config, "clusters": 2 if config["block_m"] == 256 else 1}
            for config in configs
        ]
        # PAIR uses MAX_STAGES. Non-gated activations occupy twice the shared
        # memory, so BM128/BN256 cannot fit even one stage.
        for bm, bn, gated_stages, ungated_stages in (
            (8, 128, 6, 6),
            (8, 256, 6, 6),
            (64, 128, 4, 4),
            (64, 256, 4, 2),
            (128, 128, 3, 2),
            (128, 256, 2, 0),
        ):
            for gated, stages in ((True, gated_stages), (False, ungated_stages)):
                if not stages:
                    continue
                configs.append(
                    {
                        "block_m": bm,
                        "block_n": bn,
                        "warp_n": 4,
                        **({"stages": stages} if include_stages else {}),
                        "red_store": bm != 8,
                        "clusters": 2,
                        "gated": gated,
                    }
                )
    if gmem:
        configs = [
            {**config, "clusters": clusters}
            for config, clusters in product(configs, (1, 2, 4))
            if config["block_m"] != 256 or clusters >= 2
        ]
        configs = [
            {
                **config,
                "weight_eviction": weight_eviction,
                "epilogue_warps": epilogue_warps,
            }
            for config, weight_eviction, epilogue_warps in product(
                configs, (False, True), (4, 8)
            )
            if config["block_m"] != 8 or epilogue_warps == 4
        ]
    return configs


def _kernel_arg_permutations(
    kernel: str, *, gated: bool | None = None
) -> list[KernelArgs]:
    configs = kernel_config_permutations(kernel)
    if kernel.startswith("bf16") and kernel != "bf16_gemv":
        gated_modes = (False, True) if gated is None else (gated,)
        configs = [
            {**config, "gated": mode}
            for config, mode in product(configs, gated_modes)
            if config.get("gated", mode) == mode
        ]
    if "gmem" in kernel:
        # Preferred cluster fallback is a launch option, not a separate instantiation.
        configs = [
            {**config, "cluster_fallback": fallback}
            for config in configs
            for fallback in (
                (False, True)
                if config["block_m"] == 256 and config["clusters"] >= 4
                else (False,)
            )
        ]
    return configs


def supports_shape(
    config: KernelArgs, k: int, n: int, *, fp8: bool, gated: bool
) -> bool:
    if config.get("gemv", False):
        # GEMV's block_n is the whole UP tile; warp_n partitions it into warps.
        return (
            k % config["up_block_k"] == 0
            and k % config["block_k"] == 0
            and n % config["block_n"] == 0
        )
    if config.get("gmem", False):
        groups = config["clusters"] // (2 if config["block_m"] == 256 else 1)
        return (
            config["clusters"] in (1, 2, 4)
            and (n + 255) // 256 >= groups
            and k % 128 == 0
        )
    tile_n = config["block_n"] * config["warp_n"]
    if config.get("sm100", False):
        return tile_n <= (n + 255) // 256 * 256
    return (
        n >= tile_n
        and n % tile_n == 0
        and _sm90_gemm_fits(config, fp8=fp8, gated=gated, k=k)
    )
