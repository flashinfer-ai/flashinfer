"""JIT module generation for the SM90 FP4 MegaMoE paths and the SM120 MXFP4 x MXFP8 nosync MegaMoE
(the ``flashinfer.moe_ep`` backend ``sm120_mxfp4_mxfp8_bf16_nosync``).

The kernel resolves its shared-memory layout, task schedule and dispatch
protocol at compile time, so one module is built per (shape, plan) pair. The
plan is chosen in ``flashinfer.megamoe.heuristics`` and rendered into
``megamoe_sm90_nvfp4_config.inc`` here.
"""

import os
import re
from pathlib import Path

import jinja2

from . import env as jit_env
from .core import JitSpec, gen_jit_spec, sm120a_nvcc_flags, write_if_different


def _csrc_dir() -> Path:
    installed = jit_env.FLASHINFER_CSRC_DIR / "megamoe"
    if installed.exists():
        return installed
    checkout = Path(__file__).resolve().parents[2] / "csrc" / "megamoe"
    if checkout.exists():
        return checkout
    raise FileNotFoundError(
        f"MegaMoE CUDA sources not found (checked {installed}, {checkout})"
    )


def _gen_fp4_module(uri, template_name, filenames, render_args, use_fast_math):
    """Shared config rendering, source staging and CUDA build policy."""
    csrc = _csrc_dir()
    directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    directory.mkdir(parents=True, exist_ok=True)
    template = jinja2.Template((csrc / f"{template_name}.jinja").read_text())
    write_if_different(
        directory / f"{template_name}.inc", template.render(**render_args)
    )
    sources = []
    for filename in filenames:
        source = directory / filename
        write_if_different(source, (csrc / filename).read_text())
        sources.append(source)
    return gen_jit_spec(
        uri,
        sources,
        extra_cuda_cflags=[
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--ptxas-options=--register-usage-level=5",
            "-DENABLE_BF16",
            "-DENABLE_FP8",
        ],
        extra_cflags=["-std=c++20"],
        extra_include_paths=[directory, csrc, jit_env.FLASHINFER_CSRC_DIR],
        use_fast_math=use_fast_math,
    )


def get_megamoe_sm90_nvfp4_uri(
    plan,
    num_sms: int,
    num_max_tokens_per_rank: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation_clamp: float,
    fast_math: bool,
    num_ranks: int = 8,
) -> str:
    return (
        f"megamoe_sm90_nvfp4_r{num_ranks}_sm{num_sms}_e{num_experts}_k{num_topk}"
        f"_h{hidden}_i{intermediate_hidden}_cap{num_max_tokens_per_rank}"
        f"_bm{plan.block_m}_bn{plan.block_n}_epw{plan.num_experts_per_wave}"
        f"_st{plan.num_stages}"
        f"_{'swap' if plan.swap_ab else 'noswap'}"
        f"{'_rs' if plan.rs_swap_ab else ''}"
        f"{'_il' if plan.use_interleaved_scheduler else '_static'}"
        f"{'_push' if plan.push_dispatch else ''}"
        f"{'_noclean' if plan.no_clean_barrier else ''}"
        f"{'_mode2' if plan.use_mode2_row_decoder else ''}"
        f"{'_single' if plan.single_active_dispatch_warp else ''}"
        f"_clamp{activation_clamp:g}"
        f"{'_fm' if fast_math else ''}"
    )


def gen_megamoe_sm90_nvfp4_module(
    plan,
    num_sms: int,
    num_max_tokens_per_rank: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    activation_clamp: float,
    fast_math: bool,
    num_ranks: int = 8,
) -> JitSpec:
    uri = get_megamoe_sm90_nvfp4_uri(
        plan,
        num_sms,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        hidden,
        intermediate_hidden,
        activation_clamp,
        fast_math,
        num_ranks=num_ranks,
    )
    # Fused compiler fast-math follows the source policy.
    return _gen_fp4_module(
        uri,
        "megamoe_sm90_nvfp4_config",
        ("megamoe_sm90_nvfp4_fused.cu",),
        dict(
            num_sms=num_sms,
            num_ranks=num_ranks,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_experts=num_experts,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_experts_per_wave=plan.num_experts_per_wave,
            block_m=plan.block_m,
            block_n=plan.block_n,
            num_max_pool_tokens=plan.num_max_pool_tokens,
            num_padded_sf_pool_tokens=plan.num_padded_sf_pool_tokens,
            num_stages=plan.num_stages,
            smem_size=plan.smem_size,
            activation_clamp=activation_clamp,
            fast_math=fast_math,
            swap_ab=plan.swap_ab,
            rs_swap_ab=plan.rs_swap_ab,
            single_active_dispatch_warp=plan.single_active_dispatch_warp,
            use_mode2_row_decoder=plan.use_mode2_row_decoder,
            use_interleaved_scheduler=plan.use_interleaved_scheduler,
            push_dispatch=plan.push_dispatch,
            no_clean_barrier=plan.no_clean_barrier,
            spin_debug=os.environ.get("FLASHINFER_MEGAMOE_SPIN_DEBUG", "0") == "1",
        ),
        fast_math,
    )


# ---------------------------------------------------------------------------
# Split (BN128) family
# ---------------------------------------------------------------------------


def _split_shape_uri(
    num_sms,
    num_ranks,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    hidden,
    intermediate_hidden,
) -> str:
    return (
        f"sm{num_sms}_r{num_ranks}_e{num_experts}_k{num_topk}"
        f"_h{hidden}_i{intermediate_hidden}_cap{num_max_tokens_per_rank}"
    )


def gen_megamoe_sm90_nvfp4_split_plan_module(
    num_sms,
    num_ranks,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    hidden,
    intermediate_hidden,
) -> JitSpec:
    """Template-free module that reports the L1/L2 pipeline depth and shared
    memory budget. Those are kernel template parameters, so they must be known
    before the (slow) kernel module is built."""
    uri = "megamoe_sm90_nvfp4_split_plan_" + _split_shape_uri(
        num_sms,
        num_ranks,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        hidden,
        intermediate_hidden,
    )
    csrc = _csrc_dir()
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    os.makedirs(gen_directory, exist_ok=True)
    dest = gen_directory / "megamoe_sm90_nvfp4_split_plan.cu"
    for filename in (
        "megamoe_sm90_nvfp4_split_plan.cu",
        "megamoe_sm90_nvfp4_split_plan.cuh",
    ):
        with open(csrc / filename) as f:
            write_if_different(gen_directory / filename, f.read())
    return gen_jit_spec(
        uri,
        [dest],
        extra_cuda_cflags=["-std=c++20", "--expt-relaxed-constexpr"],
        extra_cflags=["-std=c++20"],
        extra_include_paths=[gen_directory, csrc, jit_env.FLASHINFER_CSRC_DIR],
    )


def get_megamoe_sm90_nvfp4_split_uri(
    plan,
    num_sms,
    num_ranks,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    hidden,
    intermediate_hidden,
    activation_clamp,
    fast_math,
) -> str:
    return (
        "megamoe_sm90_nvfp4_split_"
        + _split_shape_uri(
            num_sms,
            num_ranks,
            num_max_tokens_per_rank,
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
        )
        + f"_epw{plan.num_experts_per_wave}"
        + f"_l1st{plan.l1_num_stages}_l2st{plan.l2_num_stages}"
        + ("_dq" if plan.dispatch_dequant else "")
        + ("_l2ac" if plan.l2_arrival_counter else "")
        + f"_clamp{activation_clamp:g}"
        + ("_fm" if fast_math else "")
    )


def gen_megamoe_sm90_nvfp4_split_module(
    plan,
    num_sms,
    num_ranks,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    hidden,
    intermediate_hidden,
    activation_clamp,
    fast_math,
) -> JitSpec:
    uri = get_megamoe_sm90_nvfp4_split_uri(
        plan,
        num_sms,
        num_ranks,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        hidden,
        intermediate_hidden,
        activation_clamp,
        fast_math,
    )
    # Split kFastMath selects source intrinsics; retain denormals in this family.
    return _gen_fp4_module(
        uri,
        "megamoe_sm90_nvfp4_split_config",
        ("megamoe_sm90_nvfp4_split.cu",),
        dict(
            num_sms=num_sms,
            num_ranks=num_ranks,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_experts=num_experts,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_experts_per_wave=plan.num_experts_per_wave,
            num_max_pool_tokens=plan.num_max_pool_tokens,
            num_padded_sf_pool_tokens=plan.num_padded_sf_pool_tokens,
            l1_num_stages=plan.l1_num_stages,
            l1_smem_size=plan.l1_smem_size,
            l2_num_stages=plan.l2_num_stages,
            l2_smem_size=plan.l2_smem_size,
            dispatch_dequant=plan.dispatch_dequant,
            l2_arrival_counter=plan.l2_arrival_counter,
            activation_clamp=activation_clamp,
            fast_math=fast_math,
        ),
        False,
    )


def gen_megamoe_sm90_layout_module() -> JitSpec:
    csrc = _csrc_dir()
    return gen_jit_spec(
        "megamoe_sm90_layout",
        [csrc / "megamoe_sm90_layout.cu"],
        extra_include_paths=[csrc, jit_env.FLASHINFER_CSRC_DIR],
        extra_cuda_cflags=["-std=c++20", "--expt-relaxed-constexpr"],
        extra_cflags=["-std=c++20"],
    )


def gen_megamoe_sm90_mxfp4_module(
    plan,
    num_sms,
    num_ranks,
    num_max_tokens_per_rank,
    num_experts,
    num_topk,
    hidden,
    intermediate_hidden,
    activation_clamp,
    fast_math,
) -> JitSpec:
    # Include every compile-time policy in the key, including rank width.
    uri = get_megamoe_sm90_nvfp4_uri(
        plan,
        num_sms,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        hidden,
        intermediate_hidden,
        activation_clamp,
        fast_math,
        num_ranks=num_ranks,
    ).replace("nvfp4", "mxfp4")
    return _gen_fp4_module(
        uri,
        "megamoe_sm90_mxfp4_config",
        ("megamoe_sm90_mxfp4_fused.cu",),
        dict(
            plan=plan,
            num_sms=num_sms,
            num_ranks=num_ranks,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_experts=num_experts,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            activation_clamp=activation_clamp,
            fast_math=fast_math,
        ),
        fast_math,
    )


_SM120_MIN_NCCL_VERSION = (
    23007  # NCCL >= 2.30.7 (2.32.7+ recommended for multi-conn GIN)
)


def _sm120_nccl() -> tuple[Path, Path, int]:
    """Locate NCCL >= 2.30.7 headers (nccl.h + nccl_device.h) and libnccl.so.2.

    Search order: ``NCCL_HOME``, then the ``nvidia.nccl`` Python package.
    Returns ``(include_dir, library_path, nccl_version_code)``.
    """
    roots: list[Path] = []
    nccl_home = os.environ.get("NCCL_HOME")
    if nccl_home:
        roots.append(Path(nccl_home).expanduser())
    try:
        import nvidia.nccl  # type: ignore[import-not-found]

        roots.append(Path(nvidia.nccl.__path__[0]))
    except (ImportError, AttributeError, IndexError):
        pass
    for root in roots:
        include = root / "include"
        header = include / "nccl.h"
        if header.is_file() and (include / "nccl_device.h").is_file():
            match = re.search(
                r"#define\s+NCCL_VERSION_CODE\s+(\d+)", header.read_text()
            )
            version = int(match.group(1)) if match else 0
            if version < _SM120_MIN_NCCL_VERSION:
                raise RuntimeError(
                    f"SM120 MegaMoE requires NCCL >= {_SM120_MIN_NCCL_VERSION} headers, "
                    f"{header} reports {version}"
                )
            for lib_dir in (
                root / "lib",
                root / "lib64",
                root / "lib" / "x86_64-linux-gnu",
                root / "lib" / "aarch64-linux-gnu",
            ):
                library = lib_dir / "libnccl.so.2"
                if library.is_file():
                    return include.resolve(), library.resolve(), version
    raise RuntimeError(
        "NCCL >= 2.30.7 development files (nccl.h, nccl_device.h, libnccl.so.2) were not found; "
        "set NCCL_HOME or install nvidia-nccl-cu13>=2.30.7"
    )


# Groups of up to 8 ranks (one host) load the default build; larger groups, up to 32 ranks across
# hosts, a build with room for 32 ranks and 64 local experts per rank (kMaxWorld / kMaxEl)
SM120_MAX_WORLD = 8
SM120_WIDE_MAX_WORLD = 32


def _sm120_world_flags(wide: bool) -> tuple[str, list[str]]:
    if not wide:
        return "", []
    return "_w32", [f"-DFLASHINFER_MEGAMOE_SM120_MAX_WORLD={SM120_WIDE_MAX_WORLD}"]


SM120_ACT_FORMATS = (
    "mxfp8",
    "mxfp4",
    "nvfp4",
)  # FLASHINFER_MEGAMOE_SM120_ACT = the index
SM120_COMBINE_DTYPES = ("bf16", "fp8")
SM120_COMB_DTYPES = SM120_COMBINE_DTYPES
_SM120_COMB_CODES = {"bf16": 0, "fp8": 2}


def gen_megamoe_sm120_mxfp4_module(
    fast_math: bool,
    gin_type: int | None = None,
    wide: bool = False,
    act_format: str = "mxfp8",
    combine_dtype: str = "bf16",
) -> JitSpec:
    """SM120 MXFP4 nosync MegaMoE. Shapes are runtime arguments: one module per fast-math policy,
    P2P only (``gin_type`` None) or with NIC (GIN) pairs built for one NCCL GIN backend, so that
    the kernel inlines only that backend's put / signal code. ``wide``: the build for groups of 9
    to 32 ranks. ``act_format``: the activation format the kernel quantizes to and multiplies in
    (one of ``SM120_ACT_FORMATS``; the weights are MXFP4 / NVFP4 E2M1). ``combine_dtype``: the
    FC2 combine partial format (``"bf16"`` default, or ``"fp8"`` per-128-col E4M3 + fp32 scale)."""
    csrc = _csrc_dir()
    tag, world_flags = _sm120_world_flags(wide)
    if act_format not in SM120_ACT_FORMATS:
        raise ValueError(
            f"act_format must be one of {SM120_ACT_FORMATS}, got {act_format!r}"
        )
    if combine_dtype not in SM120_COMBINE_DTYPES:
        raise ValueError(
            f"combine_dtype must be one of {SM120_COMBINE_DTYPES}, got {combine_dtype!r}"
        )
    uri = (
        "megamoe_sm120_mxfp4"
        + ("" if act_format == "mxfp8" else f"_a_{act_format}")
        + ("" if combine_dtype == "bf16" else f"_c_{combine_dtype}")
    )
    cflags = [
        "-std=c++17",
        f"-DFLASHINFER_MEGAMOE_SM120_ACT={SM120_ACT_FORMATS.index(act_format)}",
        *(
            []
            if combine_dtype == "bf16"
            else [f"-DFLASHINFER_MEGAMOE_SM120_COMB={_SM120_COMB_CODES[combine_dtype]}"]
        ),
        *world_flags,
    ]
    ldflags: list[str] = []
    includes: list[str | Path] = [csrc, jit_env.FLASHINFER_CSRC_DIR]
    if gin_type is not None:
        from flashinfer.moe_ep.shims.sm120.cake_mxfp4.cake_jit import GIN_BACKENDS

        names = {t: (name, flags) for name, (t, flags) in GIN_BACKENDS.items()}
        if gin_type not in names:
            raise ValueError(f"unsupported NCCL GIN type {gin_type}")
        backend, backend_flags = names[gin_type]
        include, library, nccl_ver = _sm120_nccl()
        nccl_tag = "" if nccl_ver == _SM120_MIN_NCCL_VERSION else f"_nccl{nccl_ver}"
        uri += f"_gin_{backend}{nccl_tag}"
        cflags += [
            "-DFLASHINFER_MEGAMOE_SM120_GIN=1",
            "-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE",
            *backend_flags,
        ]
        ldflags = [str(library), f"-Wl,-rpath,{library.parent}"]
        includes.append(include)
    uri += tag + ("_fm" if fast_math else "")
    directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "megamoe_sm120_mxfp4.cu"
    write_if_different(source, (csrc / "megamoe_sm120_mxfp4.cu").read_text())
    return gen_jit_spec(
        uri,
        [source],
        extra_cuda_cflags=[*cflags, *sm120a_nvcc_flags],
        extra_ldflags=ldflags or None,
        extra_include_paths=includes,
        use_fast_math=fast_math,
    )


def gen_megamoe_sm120_gin_session_module(wide: bool = False) -> JitSpec:
    """SM120 MegaMoE NIC transport session: NCCL window, LSA peer pointers, device communicator.
    ``wide``: the session of the 32-rank kernel build (it asks NCCL for 3 * 32 GIN signals)."""
    include, library, nccl_ver = _sm120_nccl()
    tag, world_flags = _sm120_world_flags(wide)
    nccl_tag = "" if nccl_ver == _SM120_MIN_NCCL_VERSION else f"_nccl{nccl_ver}"
    uri = "megamoe_sm120_gin_session" + tag + nccl_tag
    directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "megamoe_sm120_gin_session.cu"
    write_if_different(
        source, (_csrc_dir() / "megamoe_sm120_gin_session.cu").read_text()
    )
    return gen_jit_spec(
        uri,
        [source],
        extra_cuda_cflags=["-std=c++17", *world_flags, *sm120a_nvcc_flags],
        extra_ldflags=[str(library), f"-Wl,-rpath,{library.parent}"],
        extra_include_paths=[include, jit_env.FLASHINFER_CSRC_DIR],
    )
