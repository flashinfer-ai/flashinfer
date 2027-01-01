"""Offline tuning for CuTe DSL MegaMoE backends.

``--arch auto`` selects SM107 on Rubin and SM100 otherwise. The
``sm90_fp8_*`` / ``sm90_mxfp4`` / ``sm90_int4`` / ``sm90_bf16`` select
Hopper tuners. BF16 and mixed BF16/MXFP8 use the SM100 tuner. MXFP4/MXFP8 is
supported on SM100 and SM107.

Match the deployment's GPU, EP world size, geometry, and token capacity::

    torchrun --nproc_per_node=4 -m flashinfer.moe_ep.tune \
        --arch sm100 --dtype nvfp4 --hidden 7168 --intermediate 2048 \
        --num-experts 256 --topk 8 --max-tokens 8 512 2048

Use ``--implementation legacy`` to tune the retained SM100 NVFP4 inference kernel.

Hopper Humming MXFP4 fused (the scale ABI is selected automatically)::

    torchrun --nproc_per_node=4 -m flashinfer.moe_ep.tune \\
        --dtype sm90_mxfp4 \\
        --hidden 7168 --intermediate 3072 --num-experts 384 --topk 6 \\
        --max-tokens 8 32 64 128 256 512 1024 2048

``--intermediate`` is the width after activation. Use ``MEGA_NO_DIST=1`` for
single-rank tuning.

``--dtype sm120_mxfp4_mxfp8_cutedsl`` and ``--dtype sm120_mxfp8_mxfp8_cutedsl``
tune the SM120 CuTeDSL split MegaMoE backends (W4A8 MXFP4xMXFP8 and W8A8
MXFP8xMXFP8) on the launched topology and record the winning knobs into
``FLASHINFER_MOE_EP_KNOB_CACHE``::

    torchrun --nproc_per_node=8 -m flashinfer.moe_ep.tune \
        --dtype sm120_mxfp8_mxfp8_cutedsl \
        --hidden 2944 --intermediate 14592 --num-experts 128 --topk 4 \
        --max-tokens 16 64 128 256 512 1024 2048 4096

``--dtype sm120_mxfp4_mxfp8`` tunes the transport table of the SM120 Cake MegaMoE
backend (``transport_table="tuned"``) on the launched topology::

    torchrun --nproc_per_node=8 -m flashinfer.moe_ep.tune --dtype sm120_mxfp4_mxfp8 \\
        --hidden 4096 --intermediate 2048 --num-experts 256 --topk 6 \\
        --max-tokens 512 2048 8192 [--shared-expert]

Atomic reduction candidates require
``--allow-nondeterministic`` and an engine configuration that enables IKR.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import List, Optional

from .sm90_routing import (
    SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
    SM90_ROUTING_PROFILE_PUBLISHED_EXACT_BALANCED,
    normalize_sm90_routing_profile,
)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse offline workload, pipeline and sweep options without starting CUDA."""
    parser = argparse.ArgumentParser(
        prog="python -m flashinfer.moe_ep.tune",
        description="Offline cutedsl mega-MoE knob tuner (writes the knob cache).",
    )
    parser.add_argument(
        "--dtype",
        choices=(
            "nvfp4",
            "mxfp8_e4m3",
            "mxfp8_e5m2",
            "mxfp4",
            "mxfp4_mxfp8",
            "sm120_mxfp4_mxfp8",
            "sm120_mxfp4_mxfp8_cutedsl",
            "sm120_mxfp8_mxfp8_cutedsl",
            "sm120_nvfp4_nvfp4_cutedsl",
            "sm90_fp8_e4m3",
            "sm90_fp8_e5m2",
            "sm90_bf16",
            "sm90_mxfp4",
            "sm90_int4",
            "bf16",
            "bf16_mxfp8_e4m3",
            "bf16_mxfp8_e5m2",
        ),
        default="nvfp4",
    )
    parser.add_argument(
        "--routing-profile",
        choices=(
            SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
            SM90_ROUTING_PROFILE_PUBLISHED_EXACT_BALANCED,
        ),
        default=None,
        help="canonical routing workload identity (sm90_mxfp4/sm90_int4; default: "
        "the PR4688 block-permutation workload)",
    )
    parser.add_argument(
        "--fp8-scale-mode",
        choices=("per_tensor", "blockwise", "mxfp4_hybrid"),
        default=None,
        help="scale ABI: per_tensor by default for existing dtypes; fixed to "
        "mxfp4_hybrid for sm90_mxfp4/sm90_int4",
    )
    parser.add_argument(
        "--arch",
        choices=("auto", "sm90", "sm100", "sm107", "sm120"),
        default="auto",
        help="backend family; auto selects sm107 on Rubin, sm100 otherwise; "
        "sm90_fp8_* / sm90_mxfp4 / sm90_int4 / sm90_bf16 dtypes select sm90",
    )
    parser.add_argument(
        "--implementation",
        choices=("default", "legacy", "next", "internal"),
        default="default",
        help="internal selects the alternate block-scaled CuTe DSL provider "
        "on SM100 and SM107. legacy selects the retained SM100 NVFP4 inference "
        "kernel. next is a deprecated alias for default on SM100.",
    )
    parser.add_argument(
        "--shared-expert",
        action="store_true",
        help="sm120_mxfp4_mxfp8: tune the in-kernel FP8 shared-expert variant",
    )
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument(
        "--intermediate",
        type=int,
        required=True,
        help="model width after activation "
        "(*MegaMoeConfig.intermediate_size convention)",
    )
    parser.add_argument("--num-experts", type=int, required=True)
    parser.add_argument("--topk", type=int, required=True)
    parser.add_argument(
        "--max-tokens",
        type=int,
        nargs="+",
        required=True,
        help="buffer capacities (tokens/rank) to tune, one "
        "sweep each — use the engine's actual buffer size(s)",
    )
    parser.add_argument(
        "--combine-dtype",
        choices=("bf16", "mxfp8", "nvfp4"),
        default="bf16",
        help="cross-rank FC2 return format (SM100 NVFP4 or SM107)",
    )
    parser.add_argument(
        "--kernel-variant",
        choices=("inference", "genphase", "auto"),
        default="inference",
        help="kernel composition; auto compares eligible SM100 and SM107 variants; "
        "GenPhase capacity <= 1024",
    )
    parser.add_argument(
        "--gate-up-clamp",
        type=float,
        default=None,
        help="numeric gate/up clamp (default: 10 for sm90_mxfp4/sm90_int4; disabled "
        "for other dtypes)",
    )
    parser.add_argument(
        "--activation",
        choices=("swiglu", "situ"),
        default="swiglu",
        help="SM100 Standard or SM107 activation. SiTU requires --situ-beta "
        "and also --situ-linear-beta on SM107.",
    )
    parser.add_argument("--situ-beta", type=float)
    parser.add_argument("--situ-linear-beta", type=float)
    parser.add_argument(
        "--input-norm-const",
        type=float,
        default=1.0,
        help="SM107 NVFP4 input quantization normalization",
    )
    parser.add_argument(
        "--fc1-alpha",
        type=float,
        default=1.0,
        help="SM107 NVFP4 FC1 accumulator multiplier for every expert",
    )
    parser.add_argument(
        "--fc2-alpha",
        type=float,
        default=1.0,
        help="SM107 NVFP4 FC2 accumulator multiplier for every expert",
    )
    parser.add_argument(
        "--fc1-norm-const",
        type=float,
        default=1.0,
        help="SM107 NVFP4 intermediate quantization normalization",
    )
    parser.add_argument(
        "--allow-nondeterministic",
        action="store_true",
        help="also sweep in_kernel_fc2_reduce candidates",
    )
    parser.add_argument(
        "--do-finalize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="finalize expert outputs; disable to leave finalization to the caller "
        "after EP communication completes (SM100 NVFP4)",
    )
    parser.add_argument(
        "--apply-routing-weights-before-fc2",
        "--apply-topk-in-fc1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply routing weights before FC2; disable for post-FC2 weighting",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="truncate the candidate list per variant (smoke testing)",
    )
    parser.add_argument(
        "--live-tokens",
        type=int,
        default=None,
        help="live token count to stage and time (default: the bucket size). "
        "Use a decode-like count (e.g. 256) to tune for decode steps while "
        "keeping the engine's buffer bucket. The measured count is recorded as "
        "live_tokens in JSON; entries are keyed by capacity and live tokens, so "
        "multiple workloads can share one cache file. For sm90_mxfp4/sm90_int4, "
        "an explicit value must equal every --max-tokens bucket.",
    )
    parser.add_argument(
        "--skew",
        type=float,
        default=None,
        help="target per-launch expert-load skew (max-load/mean-load) for the "
        "tuning routing, e.g. 18 for the DSV4-measured mean. Default keeps "
        "the near-uniform random routing — which CANNOT discriminate "
        "skew-sensitive knobs (load_balance_mode, scheduling); pass the "
        "measured production ratio (FI_MOE_EP_LOAD_STATS cold run).",
    )
    parser.add_argument(
        "--sweep",
        choices=("default", "schedule"),
        default="default",
        help="'default' sweeps tile/flag_batch/token-back(/ikr); 'schedule' "
        "pins those from --base-knobs (or the current cache winner) and "
        "sweeps load_balance_mode x group_hint — the skew-sensitive axes.",
    )
    parser.add_argument(
        "--base-knobs",
        type=str,
        default=None,
        help="JSON knob dict used as the base for --sweep schedule "
        "(default: resolve the current cache/heuristic winner for this key)",
    )
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--timed-iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--routes",
        type=str,
        default="balanced,power_law",
        help="SM120 CuTeDSL route distributions to measure (comma list of balanced,power_law)",
    )
    parser.add_argument(
        "--cold-l2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="SM120 CuTeDSL: flush L2 cache between timed iterations (default: on)",
    )
    parser.add_argument(
        "--export-tuned-table",
        type=str,
        default=None,
        help="SM120 CuTeDSL: optional path to also export a tuned_table.json-compatible entry file",
    )
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    args._routing_profile_specified = args.routing_profile is not None
    if args.routing_profile is None:
        args.routing_profile = SM90_ROUTING_PROFILE_BLOCK_PERMUTATION
    if args.fp8_scale_mode is None:
        args.fp8_scale_mode = (
            "mxfp4_hybrid"
            if args.dtype in ("sm90_mxfp4", "sm90_int4")
            else "per_tensor"
        )
    if args.gate_up_clamp is None and args.dtype in ("sm90_mxfp4", "sm90_int4"):
        args.gate_up_clamp = 10.0
    return args


def _argument_error(args: argparse.Namespace) -> Optional[str]:
    """Return an error for unsupported dtype-specific tuning options."""
    if args.kernel_variant == "auto":
        if args.arch not in ("auto", "sm100", "sm107") or args.dtype not in (
            "nvfp4",
            "mxfp8_e4m3",
            "mxfp8_e5m2",
            "mxfp4_mxfp8",
            "mxfp4",
        ):
            return "--kernel-variant auto requires SM100 or SM107 block-scaled quantization"
        if args.warmup_iters < 1 or args.timed_iters < 1:
            return "--warmup-iters and --timed-iters must be positive"
        if args.max_candidates is not None and args.max_candidates < 1:
            return "--max-candidates must be positive"
    is_packed_sm90 = args.dtype in ("sm90_mxfp4", "sm90_int4")

    if not is_packed_sm90:
        if args._routing_profile_specified:
            return "--routing-profile is only wired for --dtype sm90_mxfp4/sm90_int4"
        if args.fp8_scale_mode == "mxfp4_hybrid":
            return "--fp8-scale-mode mxfp4_hybrid requires --dtype sm90_mxfp4/sm90_int4"
        return None

    if args.fp8_scale_mode != "mxfp4_hybrid":
        return f"--dtype {args.dtype} fixes --fp8-scale-mode mxfp4_hybrid"
    if args.combine_dtype != "bf16":
        return f"--dtype {args.dtype} fixes --combine-dtype bf16"
    try:
        normalize_sm90_routing_profile(args.routing_profile)
    except ValueError as exc:
        return str(exc)
    if args.seed != 0:
        return (
            f"--dtype {args.dtype} requires --seed 0 to match the tuning "
            "workload used by the cache"
        )
    if args.live_tokens is not None and any(
        args.live_tokens != max_tokens for max_tokens in args.max_tokens
    ):
        return (
            f"--dtype {args.dtype} requires --live-tokens to equal every "
            "--max-tokens value because live tokens are not part of the "
            "persistent cache key; omit --live-tokens for per-bucket tuning"
        )
    if args.allow_nondeterministic:
        return (
            f"--allow-nondeterministic is not applicable to {args.dtype}; "
            "candidates disable in-kernel FC2 reduction"
        )
    if args.sweep != "default" or args.base_knobs is not None:
        return (
            f"{args.dtype} accepts only --sweep default with no --base-knobs; "
            "candidates come from the format's Hopper candidate set"
        )
    if args.skew is not None:
        return (
            f"--skew is not applicable to {args.dtype} offline tuning; its "
            "canonical input recipe fixes deterministic balanced routing"
        )
    if args.max_candidates is not None and args.max_candidates <= 0:
        return "--max-candidates must be positive"
    return None


def _resolve_arch(arch: str) -> str:
    if arch != "auto":
        return arch
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7):
        return "sm107"
    return "sm100"


def main(argv: Optional[List[str]] = None) -> int:
    """Validate CLI options and run the architecture-specific offline tuner.

    Invalid argument combinations return 2 before importing a backend tuner;
    valid requests return the selected tuner's exit code.
    """
    args = _parse_args(argv)
    error = _argument_error(args)
    if error is not None:
        print(error, file=sys.stderr)
        return 2

    if args.dtype == "sm120_mxfp4_mxfp8":
        if args.implementation != "default":
            print(
                f"--implementation {args.implementation} requires SM100",
                file=sys.stderr,
            )
            return 2
        if args.arch != "auto":
            print("sm120_mxfp4_mxfp8 requires --arch auto", file=sys.stderr)
            return 2
        tuner = importlib.import_module(
            ".backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_tuner", __package__
        )
        return tuner.run_tuning(args)
    if args.dtype in (
        "sm120_mxfp4_mxfp8_cutedsl",
        "sm120_mxfp8_mxfp8_cutedsl",
        "sm120_nvfp4_nvfp4_cutedsl",
    ):
        if args.implementation != "default":
            print(
                f"--implementation {args.implementation} requires SM100",
                file=sys.stderr,
            )
            return 2
        if args.arch not in ("auto", "sm120"):
            print(
                f"{args.dtype} requires --arch auto or sm120",
                file=sys.stderr,
            )
            return 2
        if args.shared_expert:
            print(
                "--shared-expert requires --dtype sm120_mxfp4_mxfp8",
                file=sys.stderr,
            )
            return 2
        if args.kernel_variant != "inference":
            print(
                f"{args.dtype} requires --kernel-variant inference",
                file=sys.stderr,
            )
            return 2
        if args.warmup_iters < 1 or args.timed_iters < 1:
            print("--warmup-iters and --timed-iters must be positive", file=sys.stderr)
            return 2
        if args.max_candidates is not None and args.max_candidates < 1:
            print("--max-candidates must be positive", file=sys.stderr)
            return 2
        pkg_name = {
            "sm120_mxfp4_mxfp8_cutedsl": ".backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cutedsl.tuner",
            "sm120_mxfp8_mxfp8_cutedsl": ".backends.mega.kernel.sm120.mxfp8_mxfp8_bf16_cutedsl.tuner",
            "sm120_nvfp4_nvfp4_cutedsl": ".backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cutedsl.tuner",
        }[args.dtype]
        tuner = importlib.import_module(pkg_name, __package__)
        return tuner.run_tuning(args)
    if args.shared_expert:
        print("--shared-expert requires --dtype sm120_mxfp4_mxfp8", file=sys.stderr)
        return 2
    if args.dtype in ("sm90_mxfp4", "sm90_int4"):
        if args.arch not in ("auto", "sm90"):
            print(f"{args.dtype} requires --arch auto or sm90", file=sys.stderr)
            return 2
        family = "sm90"
        backend = f"fp8_{args.dtype.removeprefix('sm90_')}_bf16_pull_cutedsl"
    elif args.dtype.startswith("sm90_"):
        if args.arch not in ("auto", "sm90"):
            print("sm90_* dtypes require --arch auto or sm90", file=sys.stderr)
            return 2
        family = "sm90"
        backend = (
            "bf16_bf16_bf16_pull_cutedsl"
            if args.dtype == "sm90_bf16"
            else "fp8_fp8_bf16_pull_cutedsl"
        )
    else:
        family = _resolve_arch(args.arch)
        if family in ("sm90", "sm120") or (
            family == "sm107" and args.dtype.startswith("bf16")
        ):
            print(f"--dtype {args.dtype} is unsupported on {family}", file=sys.stderr)
            return 2
        if args.dtype == "mxfp4":
            if family != "sm107":
                print("--dtype mxfp4 requires SM107", file=sys.stderr)
                return 2
            backend = "mxfp4_mxfp4_bf16_cutedsl"
        elif args.dtype == "mxfp4_mxfp8":
            backend = (
                "mxfp8_mxfp4_bf16_cutedsl"
                if family == "sm107"
                else "mxfp8_mxfp8_bf16_cutedsl"
            )
        elif args.dtype == "nvfp4":
            backend = "nvfp4_nvfp4_bf16_cutedsl"
        elif args.dtype == "bf16":
            backend = "bf16_bf16_bf16_cutedsl"
        elif args.dtype.startswith("bf16_mxfp8"):
            backend = "bf16_mxfp8_bf16_cutedsl"
        else:
            backend = "mxfp8_mxfp8_bf16_cutedsl"

    sm100_block_scaled = family == "sm100" and args.dtype in (
        "nvfp4",
        "mxfp8_e4m3",
        "mxfp8_e5m2",
        "mxfp4_mxfp8",
    )
    if args.implementation == "next" and not sm100_block_scaled:
        print(
            "--implementation next requires SM100 block-scaled quantization",
            file=sys.stderr,
        )
        return 2
    if args.implementation == "legacy" and not (
        family == "sm100"
        and args.dtype == "nvfp4"
        and args.kernel_variant == "inference"
    ):
        print(
            "--implementation legacy requires SM100 NVFP4 with --kernel-variant inference",
            file=sys.stderr,
        )
        return 2
    if args.implementation == "internal" and not (
        sm100_block_scaled
        or (
            family == "sm107"
            and args.dtype
            in ("nvfp4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8")
        )
    ):
        print(
            "--implementation internal requires SM100 or SM107 block-scaled quantization",
            file=sys.stderr,
        )
        return 2
    use_sm100_native = sm100_block_scaled and args.implementation != "legacy"

    if family == "sm100" and args.kernel_variant == "auto":
        if not args.do_finalize:
            print("Blackwell variant auto requires --do-finalize", file=sys.stderr)
            return 2
        if args.base_knobs is not None:
            print(
                "Blackwell --base-knobs requires an explicit --kernel-variant",
                file=sys.stderr,
            )
            return 2

    if not args.do_finalize or (
        not args.apply_routing_weights_before_fc2
        and args.kernel_variant != "genphase"
        and family != "sm107"
    ):
        if family != "sm100" or not (
            args.dtype == "nvfp4"
            or (use_sm100_native and args.kernel_variant in ("inference", "auto"))
        ):
            print(
                "caller finalization and routing-weight placement require SM100 "
                "NVFP4 or the standard block-scaled implementation",
                file=sys.stderr,
            )
            return 2
        if args.allow_nondeterministic:
            print(
                "--allow-nondeterministic requires --do-finalize and FC1 routing weights",
                file=sys.stderr,
            )
            return 2
        if not args.do_finalize and args.combine_dtype != "bf16":
            print("--no-do-finalize requires --combine-dtype bf16", file=sys.stderr)
            return 2

    if (
        family != "sm107"
        and args.combine_dtype != "bf16"
        and args.dtype != "nvfp4"
        and not use_sm100_native
    ):
        print("--combine-dtype requires block-scaled SM100 or SM107", file=sys.stderr)
        return 2
    if args.kernel_variant == "genphase" and args.combine_dtype != "bf16":
        print("GenPhase requires --combine-dtype bf16", file=sys.stderr)
        return 2
    if family == "sm100" and args.kernel_variant == "genphase" and not args.do_finalize:
        print("Blackwell GenPhase requires --do-finalize", file=sys.stderr)
        return 2

    if (
        args.kernel_variant == "genphase"
        and family != "sm107"
        and not (sm100_block_scaled and not args.allow_nondeterministic)
    ):
        print(
            "GenPhase requires SM107 or SM100 block-scaled quantization with deterministic reduction",
            file=sys.stderr,
        )
        return 2

    activation_requested = (
        args.activation != "swiglu"
        or args.situ_beta is not None
        or args.situ_linear_beta is not None
    )
    scaling_requested = any(
        getattr(args, name) != 1.0
        for name in ("input_norm_const", "fc1_alpha", "fc2_alpha", "fc1_norm_const")
    )
    if (
        family != "sm107"
        and not (use_sm100_native and args.kernel_variant in ("inference", "auto"))
        and not (
            family == "sm100"
            and args.kernel_variant == "genphase"
            and args.dtype == "nvfp4"
            and not activation_requested
        )
        and (activation_requested or scaling_requested)
    ):
        print(
            "activation and normalization options require SM107 or the "
            "standard SM100 implementation",
            file=sys.stderr,
        )
        return 2
    if scaling_requested and args.dtype != "nvfp4":
        print("normalization options require --dtype nvfp4", file=sys.stderr)
        return 2

    tuner = importlib.import_module(
        (
            ".backends.mega.kernel.sm100.next_tuning"
            if use_sm100_native
            else f".backends.mega.kernel.{family}.{backend}.tuner"
        ),
        __package__,
    )
    return tuner.run_tuning(args)


if __name__ == "__main__":
    sys.exit(main())
