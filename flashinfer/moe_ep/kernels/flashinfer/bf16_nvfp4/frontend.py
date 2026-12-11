# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lazy-compile NVFP4-weight, BF16-activation MegaMoE API."""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional, Tuple

import torch

from flashinfer.fused_moe.cute_dsl._cache_utils import (
    cached_source_sha256,
    canonical_cache_digest,
)
from flashinfer.moe_ep._compat import deprecated_aliases
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
    _CompiledMega,
    _compute_peer_offsets,
    ensure_not_capturing,
    free_sym_tensor,
    init_dist,
    resolve_gate_up_clamp,
    sym_zeros,
)

_MEGAMOE_DISK_MODULE_NAME = "blackwell_w4a16_megamoe"
_REDUCE_DISK_MODULE_NAME = "blackwell_w4a16_megamoe_reduce"
_MEGAMOE_KERNEL_CACHE: dict[tuple[int, str, str], Callable] = {}
_REDUCE_KERNEL_CACHE: dict[tuple[int, str, str], Callable] = {}


@functools.cache
def _w4a16_megamoe_cache_key_files() -> Tuple[str, ...]:
    """Source files whose content invalidates persisted W4A16 MegaMoE kernels."""
    pkg_dir = Path(__file__).resolve().parent
    flashinfer_root = pkg_dir.parents[3]
    pre_unif_dir = (
        flashinfer_root / "moe_ep" / "kernels" / "cutedsl_megamoe" / "pre_unification"
    )
    blackwell_dir = flashinfer_root / "fused_moe" / "cute_dsl" / "blackwell"
    files = (
        pkg_dir / "frontend.py",
        pkg_dir / "megamoe_kernel.py",
        pkg_dir / "epilogue.py",
        pkg_dir / "tmem_epilogue.py",
        pkg_dir / "fc1_fc2_fuse_sched.py",
        pkg_dir / "custom_ext.py",
        pkg_dir / "dynamic_mainloop.py",
        pkg_dir / "token_comm.py",
        pkg_dir / "topk_reduce.py",
        pkg_dir / "workspace.py",
        blackwell_dir / "moe_w4a16_kernel.py",
        blackwell_dir / "moe_w4a16_utils.py",
        blackwell_dir / "moe_finalize.py",
        blackwell_dir / "utils.py",
        flashinfer_root / "fused_moe" / "cute_dsl" / "common" / "kernel_utils.py",
        flashinfer_root / "moe_ep" / "batch_invariant" / "activation_variants.py",
        flashinfer_root / "moe_ep" / "batch_invariant" / "device.py",
        pre_unif_dir / "comm" / "sym_buffer.py",
        pre_unif_dir / "comm" / "token_comm.py",
        pre_unif_dir / "comm" / "flag_batch.py",
        pre_unif_dir / "comm" / "ptx_helpers.py",
        pre_unif_dir / "comm" / "iket_compat.py",
        pre_unif_dir / "common" / "host_utils.py",
        pre_unif_dir / "common" / "moe_utils.py",
        pre_unif_dir / "common" / "megamoe_constants.py",
        pre_unif_dir / "moe_nvfp4_swapab" / "contract.py",
        pre_unif_dir / "moe_nvfp4_swapab" / "moe_persistent_scheduler.py",
        pre_unif_dir / "moe_nvfp4_swapab" / "moe_utils.py",
        pre_unif_dir / "moe_nvfp4_swapab" / "topk_reduce.py",
    )
    return tuple(str(path) for path in files)


@functools.cache
def _w4a16_megamoe_reduce_cache_key_files() -> Tuple[str, ...]:
    """Source files whose content invalidates persisted W4A16 MegaMoE reduce kernels."""
    pkg_dir = Path(__file__).resolve().parent
    flashinfer_root = pkg_dir.parents[3]
    pre_unif_dir = (
        flashinfer_root / "moe_ep" / "kernels" / "cutedsl_megamoe" / "pre_unification"
    )
    files = (
        pkg_dir / "frontend.py",
        pre_unif_dir / "moe_nvfp4_swapab" / "topk_reduce.py",
        pre_unif_dir / "comm" / "token_comm.py",
        pre_unif_dir / "common" / "megamoe_constants.py",
        pre_unif_dir / "common" / "host_utils.py",
    )
    return tuple(str(path) for path in files)


def _w4a16_megamoe_disk_kernel_name(
    arch_cap: Tuple[int, int],
    world_size: int,
    num_tokens_per_rank: int,
    num_topk: int,
    num_total_experts: int,
    hidden: int,
    intermediate: int,
    mma_tiler_mnk: Tuple[int, int, int],
    cluster_shape_mnk: Tuple[int, int, int],
    use_2cta_instrs: bool,
    load_balance_mode: str,
    group_hint: int,
    force_static_sched: bool,
    num_sched_stages: Optional[int],
    flag_batch: int,
    epi_flag_batch: Tuple[int, int],
    in_kernel_fc2_reduce: bool,
    token_back_mode: str,
    gate_up_clamp: Optional[float],
    apply_routing_weights_before_fc2: bool,
    activation: str,
    swiglu_alpha: Optional[float],
    swiglu_beta: Optional[float],
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
    batch_invariant: bool,
    max_active_clusters: int,
    has_reduced_output: bool,
    has_fc1_norm_const: bool,
    staging_spec: Optional[Tuple[torch.dtype, bool]],
    fc1_weight_dtype: torch.dtype,
    fc1_weight_sf_dtype: torch.dtype,
    fc2_weight_dtype: torch.dtype,
    fc2_weight_sf_dtype: torch.dtype,
    compile_options: str,
    use_ncu: bool,
    has_direct_fp4_to_bf16_cvt: bool,
) -> str:
    """Symbol-safe on-disk kernel name encoding every W4A16 MegaMoE codegen parameter."""
    digest = canonical_cache_digest(
        {
            "arch_cap": arch_cap,
            "world_size": world_size,
            "num_tokens_per_rank": num_tokens_per_rank,
            "num_topk": num_topk,
            "num_total_experts": num_total_experts,
            "hidden": hidden,
            "intermediate": intermediate,
            "mma_tiler_mnk": mma_tiler_mnk,
            "cluster_shape_mnk": cluster_shape_mnk,
            "use_2cta_instrs": use_2cta_instrs,
            "load_balance_mode": load_balance_mode,
            "group_hint": group_hint,
            "force_static_sched": force_static_sched,
            "num_sched_stages": num_sched_stages,
            "flag_batch": flag_batch,
            "epi_flag_batch": epi_flag_batch,
            "in_kernel_fc2_reduce": in_kernel_fc2_reduce,
            "token_back_mode": token_back_mode,
            "gate_up_clamp": gate_up_clamp,
            "apply_routing_weights_before_fc2": apply_routing_weights_before_fc2,
            "activation": activation,
            "swiglu_alpha": swiglu_alpha,
            "swiglu_beta": swiglu_beta,
            "situ_beta": situ_beta,
            "situ_linear_beta": situ_linear_beta,
            "batch_invariant": batch_invariant,
            "max_active_clusters": max_active_clusters,
            "has_reduced_output": has_reduced_output,
            "has_fc1_norm_const": has_fc1_norm_const,
            "staging_spec": staging_spec,
            "fc1_weight_dtype": fc1_weight_dtype,
            "fc1_weight_sf_dtype": fc1_weight_sf_dtype,
            "fc2_weight_dtype": fc2_weight_dtype,
            "fc2_weight_sf_dtype": fc2_weight_sf_dtype,
            "compile_options": compile_options,
            "use_ncu": use_ncu,
            "has_direct_fp4_to_bf16_cvt": has_direct_fp4_to_bf16_cvt,
        }
    )
    m, n, k = mma_tiler_mnk
    cm, cn, _ = cluster_shape_mnk
    return f"sm{arch_cap[0]}{arch_cap[1]}_t{m}x{n}x{k}_c{cm}x{cn}_{digest}"


def _w4a16_megamoe_reduce_disk_kernel_name(
    arch_cap: Tuple[int, int],
    sm_arch: str,
    hidden: int,
    num_topk: int,
    num_total_experts: int,
    apply_routing_weights_before_fc2: bool,
    batch_invariant: bool,
    combined_dtype: torch.dtype,
    output_dtype: torch.dtype,
    scores_dtype: Optional[torch.dtype],
    topk_idx_dtype: Optional[torch.dtype],
) -> str:
    """Symbol-safe on-disk kernel name encoding every W4A16 MegaMoE reduce codegen parameter."""
    digest = canonical_cache_digest(
        {
            "arch_cap": arch_cap,
            "sm_arch": sm_arch,
            "hidden": hidden,
            "num_topk": num_topk,
            "num_total_experts": num_total_experts,
            "apply_routing_weights_before_fc2": apply_routing_weights_before_fc2,
            "batch_invariant": batch_invariant,
            "combined_dtype": combined_dtype,
            "output_dtype": output_dtype,
            "scores_dtype": scores_dtype,
            "topk_idx_dtype": topk_idx_dtype,
        }
    )
    return f"sm{arch_cap[0]}{arch_cap[1]}_h{hidden}_k{num_topk}_{digest}"


@deprecated_aliases(
    apply_topk_in_fc1="apply_routing_weights_before_fc2",
    defer_topk_reduce="use_custom_finalize",
)
@dataclasses.dataclass(frozen=True)
class MegaMoEBf16Nvfp4Config:
    """Compile-time and launch-time W4A16 MegaMoE configuration."""

    rank: int
    world_size: int
    num_tokens_per_rank: int
    num_topk: int
    num_total_experts: int
    hidden: int
    intermediate: int
    mma_tiler_mnk: Tuple[int, int, int] = (256, 128, 256)
    cluster_shape_mnk: Tuple[int, int, int] = (2, 1, 1)
    use_2cta_instrs: bool = True
    load_balance_mode: Literal["static", "atomic_counter"] = "static"
    group_hint: Optional[int] = None
    force_static_sched: bool = True
    num_sched_stages: Optional[int] = None
    flag_batch: int = 1
    epi_flag_batch: Tuple[int, int] = (1, 1)
    enable_in_kernel_fc2_reduce: bool = False
    in_kernel_fc2_reduce: bool = False
    token_back_mode: Literal[
        "epi_warps", "standalone_warps", "reuse_dispatch_warps"
    ] = "epi_warps"
    gate_up_clamp: Optional[float] = None
    apply_routing_weights_before_fc2: bool = False
    enable_iket: bool = False
    swiglu_alpha: Optional[float] = None
    swiglu_beta: Optional[float] = None
    activation: Literal["swiglu", "situ"] = "swiglu"
    situ_beta: Optional[float] = None
    situ_linear_beta: Optional[float] = None
    use_custom_finalize: bool = False
    batch_invariant: bool = dataclasses.field(default=False, kw_only=True)
    has_fc1_norm_const: bool = dataclasses.field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.a16_batch_invariant import (
            validate_a16_batch_invariant,
        )

        validate_a16_batch_invariant(self)
        if self.use_custom_finalize and (
            self.enable_in_kernel_fc2_reduce or self.in_kernel_fc2_reduce
        ):
            raise ValueError(
                "use_custom_finalize requires enable_in_kernel_fc2_reduce=False "
                "and in_kernel_fc2_reduce=False."
            )
        if (self.swiglu_alpha is None) != (self.swiglu_beta is None):
            raise ValueError("swiglu_alpha and swiglu_beta must be set together.")
        if self.activation not in ("swiglu", "situ"):
            raise ValueError(
                f"activation must be 'swiglu' or 'situ', got {self.activation!r}."
            )
        if self.activation == "situ":
            if self.swiglu_alpha is not None:
                raise ValueError("SwiGLU parameters are not supported with SiTU.")
            if self.situ_beta is None:
                raise ValueError("activation='situ' requires situ_beta.")
            if not math.isfinite(self.situ_beta) or self.situ_beta <= 0:
                raise ValueError("situ_beta must be positive and finite.")
            if self.situ_linear_beta is not None and (
                not math.isfinite(self.situ_linear_beta) or self.situ_linear_beta <= 0
            ):
                raise ValueError(
                    "situ_linear_beta must be positive and finite when set."
                )
            if self.gate_up_clamp is not None and not self.batch_invariant:
                raise ValueError("gate_up_clamp is not supported with SiTU.")
        elif self.situ_beta is not None or self.situ_linear_beta is not None:
            raise ValueError("SiTU parameters require activation='situ'.")
        # Geometry knobs also arrive as JSON arrays from the benchmark.
        object.__setattr__(self, "mma_tiler_mnk", tuple(self.mma_tiler_mnk))
        object.__setattr__(self, "cluster_shape_mnk", tuple(self.cluster_shape_mnk))
        if self.load_balance_mode not in ("static", "atomic_counter"):
            raise ValueError(
                f"Unsupported load_balance_mode={self.load_balance_mode!r}."
            )
        if self.in_kernel_fc2_reduce and not self.enable_in_kernel_fc2_reduce:
            raise ValueError(
                "in_kernel_fc2_reduce knob selected without enable_in_kernel_fc2_reduce."
            )
        if self.in_kernel_fc2_reduce and self.token_back_mode != "reuse_dispatch_warps":
            raise ValueError(
                "in_kernel_fc2_reduce requires token_back_mode='reuse_dispatch_warps'."
            )
        if self.token_back_mode == "standalone_warps":
            raise ValueError("W4A16 standalone token-back is not supported.")
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("rank must be in [0, world_size).")
        if self.num_tokens_per_rank <= 0:
            raise ValueError("num_tokens_per_rank must be positive.")
        if not 1 <= self.num_topk <= 32:
            raise ValueError("num_topk must be in [1, 32].")
        if self.num_total_experts % self.world_size:
            raise ValueError("num_total_experts must be divisible by world_size.")
        if self.hidden % 32:
            raise ValueError("hidden must be divisible by 32.")
        if self.intermediate % 64:
            raise ValueError("intermediate must be divisible by 64.")
        if self.mma_tiler_mnk not in (
            (128, 32, 256),
            (128, 64, 256),
            (128, 128, 256),
            (256, 32, 256),
            (256, 64, 256),
            (256, 128, 256),
        ):
            raise ValueError(
                "W4A16 MegaMoE requires M128/N32,N64,N128 or M256/N32,N64,N128, K256."
            )
        if self.cluster_shape_mnk != (2, 1, 1) and not (
            self.cluster_shape_mnk == (1, 1, 1) and self.mma_tiler_mnk == (128, 64, 256)
        ):
            raise ValueError(
                "W4A16 requires cluster (2,1,1), or (1,1,1) for M128/N64/K256."
            )
        if self.use_2cta_instrs != (self.mma_tiler_mnk[0] == 256):
            raise ValueError("W4A16 MMA M128/M256 requires one/two-CTA instructions.")
        if self.token_back_mode not in (
            "epi_warps",
            "standalone_warps",
            "reuse_dispatch_warps",
        ):
            raise ValueError(f"unsupported token_back_mode={self.token_back_mode!r}.")

    @property
    def num_experts_per_rank(self) -> int:
        return self.num_total_experts // self.world_size


@dataclass
class MegaMoEBf16Nvfp4Inputs:
    activation: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_weight_sf: torch.Tensor
    fc1_alpha: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_sf: torch.Tensor
    fc2_alpha: torch.Tensor
    combine_output: torch.Tensor
    reduced_output: Optional[torch.Tensor] = None
    staging_inputs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    fc1_norm_const: Optional[torch.Tensor] = None


class MegaMoEBf16Nvfp4Frontend:
    """Host wrapper for ``Sm100W4A16MegaMoEKernel``."""

    def __init__(self, config: MegaMoEBf16Nvfp4Config) -> None:
        self._config = config
        self._mega: Optional[_CompiledMega] = None
        self._reduce = None
        self._staging_variants: dict[tuple[torch.dtype, bool, bool], Callable] = {}
        self._unstaged_variants: dict[bool, Callable] = {}
        self._launch_inputs: Optional[MegaMoEBf16Nvfp4Inputs] = None
        self._compile_prepare: Optional[dict] = None

    @property
    def config(self) -> MegaMoEBf16Nvfp4Config:
        return self._config

    @property
    def batch_invariant_fingerprint(self) -> Optional[str]:
        if not self.config.batch_invariant:
            return None
        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.a16_batch_invariant import (
            a16_batch_invariant_fingerprint,
        )

        return a16_batch_invariant_fingerprint(self.config)

    def set_gate_up_clamp(self, clamp: Optional[float]) -> None:
        if self._config.gate_up_clamp != clamp:
            new_config = dataclasses.replace(self._config, gate_up_clamp=clamp)
            ensure_not_capturing("set_gate_up_clamp (clamp change)")
            self.release()
            self._config = new_config

    def set_swiglu_params(self, alpha: Optional[float], beta: Optional[float]) -> None:
        """Change uniform activation constants outside capture, then re-warm."""
        new_config = dataclasses.replace(
            self._config, swiglu_alpha=alpha, swiglu_beta=beta
        )
        if new_config != self._config:
            ensure_not_capturing("set_swiglu_params (activation change)")
            self.release()
            self._config = new_config

    def apply_knobs(self, knobs: dict) -> None:
        """Apply a validated swapped-MMA tuning configuration and invalidate its compile."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            tuner,
            with_knobs,
        )

        if not tuner.is_valid_bf16_nvfp4_for_config(self.config, knobs):
            raise ValueError(
                f"unsupported BF16/NVFP4 MegaMoE knobs {knobs}: "
                f"{tuner.describe_invalid_knobs(self.config, knobs, tuner.is_valid_bf16_nvfp4_for_config)}."
            )
        tuner.reject_explicit_knobs(knobs)
        # Numerical behavior belongs to the session, not the tuner.
        new_config = with_knobs(
            self.config,
            {
                **knobs,
                "gate_up_clamp": self.config.gate_up_clamp,
                "apply_routing_weights_before_fc2": (
                    self.config.apply_routing_weights_before_fc2
                ),
                "enable_in_kernel_fc2_reduce": self.config.enable_in_kernel_fc2_reduce,
                "swiglu_alpha": self.config.swiglu_alpha,
                "swiglu_beta": self.config.swiglu_beta,
                "activation": self.config.activation,
                "situ_beta": self.config.situ_beta,
                "situ_linear_beta": self.config.situ_linear_beta,
                "use_custom_finalize": self.config.use_custom_finalize,
                "batch_invariant": self.config.batch_invariant,
            },
        )
        if new_config != self._config:
            ensure_not_capturing("apply_knobs (config change)")
            self.release()
            self._config = new_config

    def release(self) -> None:
        if self._mega is not None:
            ensure_not_capturing("workspace release (symmetric-heap free)")
            free_sym_tensor(self._mega.shared_workspace)
        self._mega = None
        self._staging_variants.clear()
        self._unstaged_variants.clear()
        self._launch_inputs = None
        self._compile_prepare = None

    @staticmethod
    def _to_cute(
        tensor: torch.Tensor, *, static_layout: bool = False, assumed_align: int = 16
    ):
        import cutlass.torch as cutlass_torch

        result = cutlass_torch.from_dlpack(tensor, assumed_align=assumed_align)
        if static_layout:
            return result
        return result.mark_layout_dynamic(
            leading_dim=cutlass_torch.get_leading_dim(tensor)
        )

    def prepare_tuning_local(self, knobs, *, config_overrides=None):
        """Construct a candidate before any rank enters a storage collective."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import tuner

        trial = type(self)(tuner.with_checked_knobs(self.config, knobs))
        overrides = dict(config_overrides or {})
        if "gate_up_clamp" in overrides:
            trial.set_gate_up_clamp(overrides.pop("gate_up_clamp"))
        if overrides:
            trial._config = dataclasses.replace(trial.config, **overrides)
        trial._compile_prepare = trial._prepare_compile_local()
        return trial

    def prepare_tuning_release(self, prepared):
        if type(prepared) is not type(self):
            raise TypeError("incompatible W4A16 tuning preparation")
        self.release()
        self.__dict__.update(prepared.__dict__)

    def prepare_tuning_allocate_local(self, prepared):
        self._allocate_compile_local()

    def prepare_tuning_collective(self, prepared):
        self._prepare_compile_symmetric()

    def _prepare_compile_local(self):
        ensure_not_capturing("cute.compile + symmetric-heap allocation")
        import cutlass

        from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4.megamoe_kernel import (
            Sm100W4A16MegaMoEKernel,
        )

        c = self.config
        cluster_size = c.cluster_shape_mnk[0] * c.cluster_shape_mnk[1]
        sm_count = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        max_active_clusters = max(1, sm_count // cluster_size)
        kernel = Sm100W4A16MegaMoEKernel(
            mma_tiler_mnk=c.mma_tiler_mnk,
            cluster_shape_mnk=c.cluster_shape_mnk,
            use_2cta_instrs=c.use_2cta_instrs,
            group_hint=c.group_hint or max_active_clusters,
            token_padding_block=c.mma_tiler_mnk[1],
            load_balance_mode=c.load_balance_mode,
            static_expert_shape=(
                c.num_experts_per_rank,
                2 * c.intermediate,
                c.hidden,
            ),
            force_static_sched=c.force_static_sched,
            num_sched_stages=c.num_sched_stages,
            ab_dtype=cutlass.BFloat16,
            world_size=c.world_size,
            num_topk=c.num_topk,
            max_tokens_per_rank=c.num_tokens_per_rank,
            hidden=c.hidden,
            in_kernel_fc2_reduce=c.in_kernel_fc2_reduce,
            token_back_mode=c.token_back_mode,
            epi_flag_batch=c.epi_flag_batch,
            flag_batch=c.flag_batch,
            gate_up_clamp=c.gate_up_clamp,
            apply_routing_weights_before_fc2=(c.apply_routing_weights_before_fc2),
            swiglu_alpha=c.swiglu_alpha,
            swiglu_beta=c.swiglu_beta,
            situ_beta=c.situ_beta,
            situ_linear_beta=c.situ_linear_beta,
            batch_invariant=c.batch_invariant,
        )
        local_bytes, shared_bytes = kernel.get_workspace_sizes()
        return dict(kernel=kernel, local_bytes=local_bytes, shared_bytes=shared_bytes)

    def _allocate_compile_local(self):
        p = self._compile_prepare
        if p is None:
            raise RuntimeError("missing local W4A16 preparation")
        try:
            p["local_workspace"] = torch.zeros(
                p["local_bytes"], dtype=torch.uint8, device="cuda"
            )
        except Exception:
            p.clear()
            self._compile_prepare = None
            raise

    def _prepare_compile_symmetric(self):
        p = self._compile_prepare
        if p is None:
            raise RuntimeError("missing local W4A16 preparation")
        shared_workspace = sym_zeros((p["shared_bytes"],), torch.uint8)
        # Keep ownership if peer mapping or compilation subsequently fails.
        self._mega = _CompiledMega(
            compiled=None,
            kernel=p["kernel"],
            local_workspace=p["local_workspace"],
            shared_workspace=shared_workspace,
            symmetric_base=0,
            peer_offsets_list=(),
        )
        self._mega.symmetric_base, self._mega.peer_offsets_list = _compute_peer_offsets(
            shared_workspace, self.config.world_size
        )

    def _ensure_compiled(self, inputs: MegaMoEBf16Nvfp4Inputs) -> _CompiledMega:
        # All input specializations share one collective workspace allocation.
        if self._mega is None:
            if self._compile_prepare is None:
                self._compile_prepare = self._prepare_compile_local()
                self._allocate_compile_local()
            self._prepare_compile_symmetric()
        mega = self._mega
        use_norm = inputs.fc1_norm_const is not None
        if inputs.staging_inputs is None:
            if use_norm not in self._unstaged_variants:
                self._unstaged_variants[use_norm] = self._compile(inputs, mega)
            mega.compiled = self._unstaged_variants[use_norm]
        else:
            key = (*self._staging_key(inputs.staging_inputs), use_norm)
            if key not in self._staging_variants:
                self._staging_variants[key] = self._compile(inputs, mega, key)
        self._compile_prepare = None
        return mega

    def _warm_staging_variants(
        self, inputs: Optional[MegaMoEBf16Nvfp4Inputs] = None
    ) -> None:
        inputs = self._launch_inputs if inputs is None else inputs
        if inputs is None or inputs.staging_inputs is None:
            return
        # Public preparation covers first-use layouts in a serving graph;
        # private autotune trials compile only the ABI they actually launch.
        assert self._mega is not None
        for dtype in (torch.int32, torch.int64):
            for vector_copy in (False, True):
                key = (dtype, vector_copy, inputs.fc1_norm_const is not None)
                if key not in self._staging_variants:
                    self._staging_variants[key] = self._compile(inputs, self._mega, key)

    def staging_variants_ready(self, use_norm: bool) -> bool:
        return self._mega is not None and all(
            (dtype, vector_copy, use_norm) in self._staging_variants
            for dtype in (torch.int32, torch.int64)
            for vector_copy in (False, True)
        )

    def _compile(
        self,
        inputs: MegaMoEBf16Nvfp4Inputs,
        mega: _CompiledMega,
        staging_key: Optional[tuple[torch.dtype, bool, bool]] = None,
    ):
        ensure_not_capturing("MegaMoE input specialization cute.compile")
        import cutlass.cute as cute

        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16_utils import (
            _HAS_DIRECT_FP4_TO_BF16_CVT,
        )
        from flashinfer.jit.cute_dsl_core import (
            _get_compile_arch,
            build_and_load_cute_dsl_kernel,
        )
        from flashinfer.utils import get_compute_capability

        c = self.config
        device = inputs.activation.device
        device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        with torch.cuda.device(device):
            sm_count = torch.cuda.get_device_properties(
                device_index
            ).multi_processor_count
            cluster_size = c.cluster_shape_mnk[0] * c.cluster_shape_mnk[1]
            max_active_clusters = max(1, sm_count // cluster_size)
            # Start with 61440 registers per CTA; the kernel redistributes this
            # pool among the five warpgroup roles.
            options = "--ptxas-options='-maxrregcount=96'"
            if c.enable_iket:
                options += " iket"
            disk_name = _w4a16_megamoe_disk_kernel_name(
                arch_cap=get_compute_capability(device),
                world_size=c.world_size,
                num_tokens_per_rank=c.num_tokens_per_rank,
                num_topk=c.num_topk,
                num_total_experts=c.num_total_experts,
                hidden=c.hidden,
                intermediate=c.intermediate,
                mma_tiler_mnk=c.mma_tiler_mnk,
                cluster_shape_mnk=c.cluster_shape_mnk,
                use_2cta_instrs=c.use_2cta_instrs,
                load_balance_mode=c.load_balance_mode,
                group_hint=c.group_hint or max_active_clusters,
                force_static_sched=c.force_static_sched,
                num_sched_stages=c.num_sched_stages,
                flag_batch=c.flag_batch,
                epi_flag_batch=c.epi_flag_batch,
                in_kernel_fc2_reduce=c.in_kernel_fc2_reduce,
                token_back_mode=c.token_back_mode,
                gate_up_clamp=c.gate_up_clamp,
                apply_routing_weights_before_fc2=c.apply_routing_weights_before_fc2,
                activation=c.activation,
                swiglu_alpha=c.swiglu_alpha,
                swiglu_beta=c.swiglu_beta,
                situ_beta=c.situ_beta,
                situ_linear_beta=c.situ_linear_beta,
                batch_invariant=c.batch_invariant,
                max_active_clusters=max_active_clusters,
                has_reduced_output=inputs.reduced_output is not None,
                has_fc1_norm_const=inputs.fc1_norm_const is not None,
                staging_spec=None if staging_key is None else staging_key[:2],
                fc1_weight_dtype=inputs.fc1_weight.dtype,
                fc1_weight_sf_dtype=inputs.fc1_weight_sf.dtype,
                fc2_weight_dtype=inputs.fc2_weight.dtype,
                fc2_weight_sf_dtype=inputs.fc2_weight_sf.dtype,
                compile_options=options,
                use_ncu=os.environ.get("MEGA_USE_NCU", "0") == "1",
                has_direct_fp4_to_bf16_cvt=_HAS_DIRECT_FP4_TO_BF16_CVT,
            )
            mem_key = (device_index, _get_compile_arch(), disk_name)
            compiled = _MEGAMOE_KERNEL_CACHE.get(mem_key)
            if compiled is None:

                def _compile_fn():
                    kwargs = self._runtime_kwargs(inputs, mega)
                    if staging_key is not None:
                        # Typed null pointers are compile descriptors, never launch inputs.
                        kwargs["staging_inputs"] = self._staging_args(
                            None, staging_key[:2]
                        )
                    kwargs["max_active_clusters"] = max_active_clusters
                    kwargs["options"] = options
                    return cute.compile(mega.kernel, **kwargs)

                key_files = _w4a16_megamoe_cache_key_files()
                compiled = build_and_load_cute_dsl_kernel(
                    _MEGAMOE_DISK_MODULE_NAME,
                    disk_name,
                    _compile_fn,
                    extra_key_files=key_files,
                    enable_tvm_ffi=False,
                    source_sha256=cached_source_sha256(key_files),
                )
                _MEGAMOE_KERNEL_CACHE[mem_key] = compiled
            return compiled

    def _staging_key(self, sources) -> tuple[torch.dtype, bool]:
        hidden, ids, _ = sources
        vector_copy = (
            hidden.stride() == (self.config.hidden, 1) and hidden.data_ptr() % 16 == 0
        )
        return ids.dtype, vector_copy

    def _staging_args(self, sources, key):
        import cutlass
        from cutlass.cute.runtime import make_ptr, nullptr
        from cutlass.cute.typing import AddressSpace

        ids_dtype, vector_copy = key
        dtypes = (
            cutlass.BFloat16,
            {torch.int32: cutlass.Int32, torch.int64: cutlass.Int64}[ids_dtype],
            cutlass.Float32,
        )
        alignments = (16 if vector_copy else 2, dtypes[1].width // 8, 4)
        args = [cutlass.Int32(0 if sources is None else sources[0].shape[0])]
        for index, (dtype, alignment) in enumerate(
            zip(dtypes, alignments, strict=True)
        ):
            tensor = None if sources is None else sources[index]
            pointer = (
                nullptr(dtype, AddressSpace.gmem, assumed_align=alignment)
                if tensor is None
                else make_ptr(
                    dtype, tensor.data_ptr(), AddressSpace.gmem, assumed_align=alignment
                )
            )
            stride = (
                # None preserves this layout choice across the JIT boundary;
                # an unannotated tuple of Python integers becomes runtime args.
                None
                if index == 0 and vector_copy
                else tuple(
                    cutlass.Int64(s)
                    for s in ((0, 0) if tensor is None else tensor.stride())
                )
            )
            args.append((pointer, stride))
        return tuple(args)

    def _runtime_kwargs(
        self, inputs: MegaMoEBf16Nvfp4Inputs, mega: _CompiledMega
    ) -> dict:
        import cuda.bindings.driver as cuda

        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            SymBufferHost,
        )

        c = self.config
        mapper = SymBufferHost(
            base_addr=mega.symmetric_base,
            offsets=tuple(mega.peer_offsets_list),
            rank_idx=c.rank,
            num_max_ranks=c.world_size,
        )
        reduced_output = inputs.reduced_output
        if reduced_output is not None:
            # Live rows vary independently of workspace capacity, including zero.
            reduced_output = self._to_cute(
                reduced_output, static_layout=True
            ).mark_compact_shape_dynamic(
                mode=0, stride_order=reduced_output.dim_order(), divisibility=1
            )
        staging_inputs = (
            None
            if inputs.staging_inputs is None
            else self._staging_args(
                inputs.staging_inputs, self._staging_key(inputs.staging_inputs)
            )
        )
        return {
            "staging_inputs": staging_inputs,
            "activation": self._to_cute(inputs.activation),
            "topk_idx": self._to_cute(inputs.topk_idx),
            "topk_weights": self._to_cute(inputs.topk_weights, static_layout=True),
            "fc1_weight": self._to_cute(inputs.fc1_weight),
            "fc1_weight_sf": self._to_cute(inputs.fc1_weight_sf),
            "fc1_alpha": self._to_cute(inputs.fc1_alpha, assumed_align=4),
            "fc2_weight": self._to_cute(inputs.fc2_weight),
            "fc2_weight_sf": self._to_cute(inputs.fc2_weight_sf),
            "fc2_alpha": self._to_cute(inputs.fc2_alpha, assumed_align=4),
            "fc1_norm_const": None
            if inputs.fc1_norm_const is None
            else self._to_cute(inputs.fc1_norm_const, assumed_align=4),
            "combine_output": self._to_cute(inputs.combine_output, static_layout=True),
            "reduced_output": reduced_output,
            "local_workspace": self._to_cute(mega.local_workspace, static_layout=True),
            "shared_workspace": self._to_cute(mega.shared_workspace),
            "peer_rank_ptr_mapper_host": mapper,
            "stream": cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        }

    def run(
        self,
        inputs: MegaMoEBf16Nvfp4Inputs,
        *,
        num_tokens: Optional[int] = None,
        sync: bool = False,
    ) -> torch.Tensor:
        n = inputs.activation.shape[0] if num_tokens is None else num_tokens
        self._validate(inputs, n)
        mega = self._ensure_compiled(inputs)
        key = (
            tuple(
                (t.data_ptr(), t.dtype, tuple(t.shape), t.stride())
                for t in inputs.staging_inputs
            )
            if inputs.staging_inputs is not None
            else None,
            inputs.activation.data_ptr(),
            inputs.topk_idx.data_ptr(),
            inputs.topk_weights.data_ptr(),
            inputs.fc1_weight.data_ptr(),
            inputs.fc1_weight_sf.data_ptr(),
            inputs.fc1_alpha.data_ptr(),
            inputs.fc2_weight.data_ptr(),
            inputs.fc2_weight_sf.data_ptr(),
            inputs.fc2_alpha.data_ptr(),
            None if inputs.fc1_norm_const is None else inputs.fc1_norm_const.data_ptr(),
            inputs.combine_output.data_ptr(),
            (
                inputs.reduced_output.data_ptr(),
                tuple(inputs.reduced_output.shape),
                inputs.reduced_output.stride(),
            )
            if inputs.reduced_output is not None
            else None,
            torch.cuda.current_stream().cuda_stream,
        )
        if mega.launch_key != key:
            mega.launch_kwargs = self._runtime_kwargs(inputs, mega)
            mega.launch_key = key
            self._launch_inputs = inputs
        if self.config.in_kernel_fc2_reduce or (
            self.config.batch_invariant and self.config.use_custom_finalize
        ):
            inputs.combine_output.zero_()
        compiled = (
            mega.compiled
            if inputs.staging_inputs is None
            else self._staging_variants[
                (
                    *self._staging_key(inputs.staging_inputs),
                    inputs.fc1_norm_const is not None,
                )
            ]
        )
        compiled(**mega.launch_kwargs)
        if sync:
            torch.cuda.synchronize()
        return inputs.combine_output[:n]

    def make_launch_thunk(self, inputs: MegaMoEBf16Nvfp4Inputs) -> Callable[[], None]:
        self._validate(
            inputs,
            inputs.reduced_output.shape[0]
            if inputs.reduced_output is not None
            else inputs.activation.shape[0],
        )
        mega = self._ensure_compiled(inputs)
        self._warm_staging_variants(inputs)
        kwargs = self._runtime_kwargs(inputs, mega)
        compiled = (
            mega.compiled
            if inputs.staging_inputs is None
            else self._staging_variants[
                (
                    *self._staging_key(inputs.staging_inputs),
                    inputs.fc1_norm_const is not None,
                )
            ]
        )
        if self.config.in_kernel_fc2_reduce or (
            self.config.batch_invariant and self.config.use_custom_finalize
        ):

            def thunk(_inputs=inputs):
                _inputs.combine_output.zero_()
                compiled(**kwargs)

            return thunk
        else:
            # The raw launch helper owns its scratch output through this closure.
            def thunk(_inputs=inputs):
                compiled(**kwargs)

            return thunk

    def _validate(self, inputs: MegaMoEBf16Nvfp4Inputs, num_tokens: int) -> None:
        c = self.config
        if not 0 <= num_tokens <= c.num_tokens_per_rank:
            raise ValueError(
                f"num_tokens must be in [0, {c.num_tokens_per_rank}], got {num_tokens}."
            )
        expected = (
            (c.num_tokens_per_rank, c.hidden),
            (c.num_tokens_per_rank, c.num_topk),
            (c.num_tokens_per_rank, c.num_topk),
            (c.num_experts_per_rank, c.hidden // 2, 2 * c.intermediate),
            (c.num_experts_per_rank, c.intermediate // 2, c.hidden),
        )
        tensors = (
            inputs.activation,
            inputs.topk_idx,
            inputs.topk_weights,
            inputs.fc1_weight,
            inputs.fc2_weight,
        )
        for name, tensor, shape in zip(
            ("activation", "topk_idx", "topk_weights", "fc1_weight", "fc2_weight"),
            tensors,
            expected,
            strict=True,
        ):
            if not tensor.is_cuda or tuple(tensor.shape) != shape:
                raise ValueError(f"{name} must be CUDA with shape {shape}.")
        if inputs.activation.dtype != torch.bfloat16:
            raise ValueError("activation must be bfloat16.")
        if (
            inputs.topk_idx.dtype != torch.int64
            or inputs.topk_weights.dtype != torch.float32
        ):
            raise ValueError("topk_idx/topk_weights must be int64/float32.")
        packed_dtypes = (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None))
        norm = inputs.fc1_norm_const
        if c.batch_invariant and (norm is not None) != c.has_fc1_norm_const:
            raise ValueError(
                "batch_invariant W4A16 normalization presence is fixed at construction"
            )
        if norm is not None and (
            norm.shape != (c.num_experts_per_rank,)
            or norm.dtype != torch.float32
            or norm.device != inputs.activation.device
            or not norm.is_contiguous()
        ):
            raise ValueError(
                "fc1_norm_const must be contiguous FP32 [local_experts] on the activation device."
            )
        for weight, scale, alpha in (
            (inputs.fc1_weight, inputs.fc1_weight_sf, inputs.fc1_alpha),
            (inputs.fc2_weight, inputs.fc2_weight_sf, inputs.fc2_alpha),
        ):
            if weight.dtype not in packed_dtypes:
                raise ValueError("W4A16 packed weights must be FP4-x2 or uint8.")
            if not weight.transpose(1, 2).is_contiguous():
                raise ValueError("W4A16 packed weights must have K-major backing.")
            padded_rows = ((weight.shape[2] + 127) // 128) * 128
            padded_columns = ((weight.shape[1] // 8 + 3) // 4) * 4
            expected_sf = (weight.shape[0], padded_rows * padded_columns)
            if scale.shape != expected_sf or scale.dtype not in (
                torch.float8_e4m3fn,
                torch.uint8,
            ):
                raise ValueError(
                    "weight scales must be native per-expert E4M3 bytes "
                    f"with shape {expected_sf}."
                )
            if alpha.shape != (c.num_experts_per_rank,) or alpha.dtype != torch.float32:
                raise ValueError("fc1_alpha/fc2_alpha must be FP32 per expert.")
            if not all(t.is_cuda and t.is_contiguous() for t in (scale, alpha)):
                raise ValueError("scales and alphas must be contiguous CUDA tensors.")
        combine_topk = 1 if c.in_kernel_fc2_reduce else c.num_topk
        if inputs.combine_output.shape != (
            c.num_tokens_per_rank,
            combine_topk,
            c.hidden,
        ) or (
            not inputs.combine_output.is_cuda
            or inputs.combine_output.dtype != torch.bfloat16
        ):
            raise ValueError(
                "combine_output must be CUDA BF16 with the expected shape."
            )
        output = inputs.reduced_output
        if c.use_custom_finalize:
            if output is not None:
                raise ValueError("use_custom_finalize does not use reduced_output.")
        elif c.in_kernel_fc2_reduce:
            if output is not None:
                raise ValueError("in_kernel_fc2_reduce does not use reduced_output.")
        elif (
            output is None
            or output.shape != (num_tokens, c.hidden)
            or output.dtype != torch.bfloat16
            or output.device != inputs.activation.device
            or not output.is_contiguous()
        ):
            raise ValueError(
                "reduced_output must be contiguous BF16 on the activation device "
                f"with shape ({num_tokens}, {c.hidden})."
            )

    def reduce_topk(self, combined, scores, output, topk_idx=None):
        """Combine BF16 FC2 partials in FP32, weighting if FC1 did not."""
        if self.config.batch_invariant and topk_idx is None:
            raise ValueError(
                "batch_invariant top-k reduction requires current topk_idx"
            )
        # Empty source ranks still execute the collective fused kernel, but
        # have no local rows to reduce and must not launch a zero-block grid.
        if output.shape[0] == 0:
            return
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute

        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            CombineFormat,
            TopkReduce,
            get_cutedsl_target_arch,
        )

        def compact(tensor):
            return self._to_cute(tensor, static_layout=True).mark_compact_shape_dynamic(
                mode=0, stride_order=tensor.dim_order(), divisibility=1
            )

        args = (
            compact(combined),
            None,
            compact(output),
            (None if self.config.apply_routing_weights_before_fc2 else compact(scores)),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        if self._reduce is None:
            ensure_not_capturing("top-k reducer cute.compile")
            from flashinfer.jit.cute_dsl_core import (
                _get_compile_arch,
                build_and_load_cute_dsl_kernel,
            )
            from flashinfer.utils import get_compute_capability

            device = output.device
            device_index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            with torch.cuda.device(device):
                sm_arch = get_cutedsl_target_arch()
                disk_name = _w4a16_megamoe_reduce_disk_kernel_name(
                    arch_cap=get_compute_capability(device),
                    sm_arch=sm_arch,
                    hidden=self.config.hidden,
                    num_topk=self.config.num_topk,
                    num_total_experts=self.config.num_total_experts,
                    apply_routing_weights_before_fc2=(
                        self.config.apply_routing_weights_before_fc2
                    ),
                    batch_invariant=self.config.batch_invariant,
                    combined_dtype=combined.dtype,
                    output_dtype=output.dtype,
                    scores_dtype=(
                        None
                        if self.config.apply_routing_weights_before_fc2
                        else scores.dtype
                    ),
                    topk_idx_dtype=(
                        topk_idx.dtype if self.config.batch_invariant else None
                    ),
                )
                mem_key = (device_index, _get_compile_arch(), disk_name)
                compiled = _REDUCE_KERNEL_CACHE.get(mem_key)
                if compiled is None:
                    reducer = TopkReduce(
                        self.config.hidden,
                        self.config.num_topk,
                        CombineFormat.parse("bf16"),
                        sm_arch=sm_arch,
                        num_experts=self.config.num_total_experts,
                        batch_invariant=self.config.batch_invariant,
                    )
                    topk_indices_arg = (
                        compact(topk_idx) if self.config.batch_invariant else None
                    )
                    key_files = _w4a16_megamoe_reduce_cache_key_files()
                    compiled = build_and_load_cute_dsl_kernel(
                        _REDUCE_DISK_MODULE_NAME,
                        disk_name,
                        lambda: cute.compile(
                            reducer, *args, topk_indices=topk_indices_arg
                        ),
                        extra_key_files=key_files,
                        enable_tvm_ffi=False,
                        source_sha256=cached_source_sha256(key_files),
                    )
                    _REDUCE_KERNEL_CACHE[mem_key] = compiled
                self._reduce = compiled
        self._reduce(
            *args,
            topk_indices=compact(topk_idx) if self.config.batch_invariant else None,
        )


@dataclass
class MegaMoEBf16Nvfp4SymmBuffer:
    num_total_experts: int
    num_max_tokens: int
    num_topk: int
    hidden: int
    intermediate: int
    rank: int
    world_size: int
    x: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    combine_output: torch.Tensor
    fc1_alpha: torch.Tensor
    fc2_alpha: torch.Tensor
    _frontend: MegaMoEBf16Nvfp4Frontend
    _sym_roots: list[torch.Tensor] = field(default_factory=list)
    _destroyed: bool = False
    _staging_inputs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default=None, repr=False
    )
    _live_fc1_alpha: Optional[torch.Tensor] = field(default=None, repr=False)
    _live_fc2_alpha: Optional[torch.Tensor] = field(default=None, repr=False)
    _live_fc1_norm_const: Optional[torch.Tensor] = field(default=None, repr=False)
    fc1_norm_const: Optional[torch.Tensor] = None
    _use_fc1_norm_const: bool = False
    _unfinalized_route_map: torch.Tensor | None = None
    _unfinalized_weights: torch.Tensor | None = None

    def _resolved_epilogue_tensors(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        fc1_alpha = (
            self._live_fc1_alpha if self._live_fc1_alpha is not None else self.fc1_alpha
        )
        fc2_alpha = (
            self._live_fc2_alpha if self._live_fc2_alpha is not None else self.fc2_alpha
        )
        if self._use_fc1_norm_const:
            fc1_norm_const = (
                self._live_fc1_norm_const
                if self._live_fc1_norm_const is not None
                else self.fc1_norm_const
            )
        else:
            fc1_norm_const = None
        return fc1_alpha, fc2_alpha, fc1_norm_const

    @property
    def kernel_combine_output(self) -> torch.Tensor:
        """A compact reduction target, or all top-k partials for external combine."""
        if self._frontend.config.in_kernel_fc2_reduce:
            # Both tactics reuse the same symmetric allocation during autotune.
            return self.combine_output.view(-1, 1, self.hidden)[: self.num_max_tokens]
        return self.combine_output

    def destroy(self) -> None:
        if not self._destroyed:
            self._staging_inputs = None
            self._live_fc1_alpha = None
            self._live_fc2_alpha = None
            self._live_fc1_norm_const = None
            self._unfinalized_route_map = None
            self._unfinalized_weights = None
            self._frontend.release()
            for root in self._sym_roots:
                free_sym_tensor(root)
            self._sym_roots.clear()
            self._destroyed = True


TransformedWeights = Tuple[torch.Tensor, torch.Tensor]


@deprecated_aliases(
    apply_topk_in_fc1="apply_routing_weights_before_fc2",
    defer_topk_reduce="use_custom_finalize",
)
def get_symm_buffer_for_bf16_nvfp4_mega_moe(
    num_total_experts: int,
    num_max_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    rank: int,
    world_size: int,
    *,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    enable_in_kernel_fc2_reduce: bool = False,
    apply_routing_weights_before_fc2: bool = False,
    fc1_alpha: torch.Tensor | int | float | None = None,
    fc2_alpha: torch.Tensor | int | float | None = None,
    token_back_mode: Optional[
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]
    ] = None,
    knobs: Optional[dict] = None,
    fc1_norm_const: torch.Tensor | int | float | None = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
    activation: Literal["swiglu", "situ"] = "swiglu",
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    use_custom_finalize: bool = False,
    batch_invariant: bool = False,
) -> MegaMoEBf16Nvfp4SymmBuffer:
    """Allocate stable per-expert scales and BF16 transport buffers.

    ``fc1_norm_const`` multiplies the post-activation/top-k values before their
    BF16 handoff, with no automatic reciprocal in ``fc2_alpha``. Omission keeps
    the unnormalized kernel specialization. Runtime overrides can enable the
    normalized specialization during eager warmup, using the same allocation.
    Later omission retains the last staged normalization. A captured graph
    retains its normalization mode; enabling it requires warmup and recapture.
    A normalized graph observes in-place updates to its captured source tensor.
    ``use_custom_finalize=True`` exposes BF16 per-route rows for caller finalization
    and requires in-kernel FC2 reduction to be disabled.
    """
    clamp = resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp, activation_clamp=activation_clamp
    )
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        _resolve_per_expert_epilogue,
        resolve_knobs,
        tuner,
        with_knobs,
    )

    cfg = MegaMoEBf16Nvfp4Config(
        rank=rank,
        world_size=world_size,
        num_tokens_per_rank=num_max_tokens,
        num_topk=num_topk,
        num_total_experts=num_total_experts,
        hidden=hidden,
        intermediate=intermediate,
        enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        gate_up_clamp=clamp,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        activation=activation,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        use_custom_finalize=use_custom_finalize,
        batch_invariant=batch_invariant,
        has_fc1_norm_const=fc1_norm_const is not None,
    )

    # Match the existing Mega cache contract: None is a pure capacity-keyed
    # lookup; an explicit dict (including {}) bypasses cache and defaults.
    if knobs is None:
        resolved_knobs, _ = resolve_knobs(
            dtype="bf16_nvfp4",
            world_size=world_size,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_total_experts,
            topk=num_topk,
            max_tokens=num_max_tokens,
            combine_dtype="bf16",
            enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
            apply_routing_weights_before_fc2=(apply_routing_weights_before_fc2),
            use_custom_finalize=use_custom_finalize,
            batch_invariant=batch_invariant,
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            gate_up_clamp=clamp,
            handoff_norm=fc1_norm_const is not None,
        )
    else:
        resolved_knobs = {}
    tuner.reject_explicit_knobs(knobs)
    optional_config = {
        **resolved_knobs,
        **({"token_back_mode": token_back_mode} if token_back_mode is not None else {}),
        **(knobs or {}),
        "gate_up_clamp": clamp,
        "enable_in_kernel_fc2_reduce": enable_in_kernel_fc2_reduce,
        "apply_routing_weights_before_fc2": apply_routing_weights_before_fc2,
        "swiglu_alpha": swiglu_alpha,
        "swiglu_beta": swiglu_beta,
        "activation": activation,
        "situ_beta": situ_beta,
        "situ_linear_beta": situ_linear_beta,
        "use_custom_finalize": use_custom_finalize,
        "batch_invariant": batch_invariant,
        "has_fc1_norm_const": fc1_norm_const is not None,
    }
    if not tuner.is_valid_bf16_nvfp4_for_config(cfg, optional_config):
        raise ValueError(
            f"unsupported BF16/NVFP4 MegaMoE knobs {optional_config}: "
            f"{tuner.describe_invalid_knobs(cfg, optional_config, tuner.is_valid_bf16_nvfp4_for_config)}."
        )
    cfg = with_knobs(cfg, optional_config)
    fc1_alpha = _resolve_per_expert_epilogue(
        "fc1_alpha", fc1_alpha, cfg.num_experts_per_rank
    )
    fc2_alpha = _resolve_per_expert_epilogue(
        "fc2_alpha", fc2_alpha, cfg.num_experts_per_rank
    )
    use_norm = fc1_norm_const is not None
    fc1_norm_const = _resolve_per_expert_epilogue(
        "fc1_norm_const", fc1_norm_const, cfg.num_experts_per_rank
    )
    x = sym_zeros((num_max_tokens, hidden), torch.bfloat16)
    topk_idx = sym_zeros((num_max_tokens, num_topk), torch.int64)
    topk_idx.fill_(-1)
    topk_weights = sym_zeros((num_max_tokens, num_topk), torch.float32)
    combine_output = sym_zeros(
        (num_max_tokens, num_topk, hidden),
        torch.bfloat16,
    )
    return MegaMoEBf16Nvfp4SymmBuffer(
        num_total_experts,
        num_max_tokens,
        num_topk,
        hidden,
        intermediate,
        rank,
        world_size,
        x,
        topk_idx,
        topk_weights,
        combine_output,
        fc1_alpha,
        fc2_alpha,
        MegaMoEBf16Nvfp4Frontend(cfg),
        [x, topk_idx, topk_weights, combine_output],
        fc1_norm_const=fc1_norm_const,
        _use_fc1_norm_const=use_norm,
    )


def bf16_nvfp4_mega_moe(
    y: Optional[torch.Tensor],
    transformed_l1: TransformedWeights,
    transformed_l2: TransformedWeights,
    symm_buffer: MegaMoEBf16Nvfp4SymmBuffer,
    *,
    num_tokens: Optional[int] = None,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    sync: bool = False,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Run W4A16 MegaMoE, returning per-route rows in deferred mode.

    Deferred workspaces require ``y=None``; otherwise ``y`` receives the
    finalized output. Returned partials borrow the symmetric workspace.
    """
    if symm_buffer._destroyed:
        raise RuntimeError("symm_buffer.destroy() was already called.")
    n = symm_buffer.num_max_tokens if num_tokens is None else num_tokens
    if symm_buffer._frontend.config.use_custom_finalize:
        if y is not None:
            raise ValueError("use_custom_finalize=True requires y=None.")
    else:
        if y is None or y.shape != (n, symm_buffer.hidden) or y.dtype != torch.bfloat16:
            raise ValueError(
                f"y must be bfloat16 with shape ({n}, {symm_buffer.hidden})."
            )
        if not y.is_cuda or not y.is_contiguous():
            raise ValueError("y must be a contiguous CUDA tensor.")
    clamp = resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp, activation_clamp=activation_clamp
    )
    if clamp is not None:
        symm_buffer._frontend.set_gate_up_clamp(clamp)
    if swiglu_alpha is not None or swiglu_beta is not None:
        symm_buffer._frontend.set_swiglu_params(swiglu_alpha, swiglu_beta)
    fc1_alpha, fc2_alpha, fc1_norm_const = symm_buffer._resolved_epilogue_tensors()
    result = symm_buffer._frontend.run(
        MegaMoEBf16Nvfp4Inputs(
            symm_buffer.x,
            symm_buffer.topk_idx,
            symm_buffer.topk_weights,
            transformed_l1[0],
            transformed_l1[1],
            fc1_alpha,
            transformed_l2[0],
            transformed_l2[1],
            fc2_alpha,
            symm_buffer.kernel_combine_output,
            None if symm_buffer._frontend.config.in_kernel_fc2_reduce else y,
            symm_buffer._staging_inputs,
            fc1_norm_const,
        ),
        num_tokens=n,
    )
    if symm_buffer._frontend.config.in_kernel_fc2_reduce:
        assert y is not None
        y.copy_(result[:, 0])
    if sync:
        torch.cuda.synchronize()
    return result if symm_buffer._frontend.config.use_custom_finalize else None


def bf16_nvfp4_mega_launch_thunk(
    transformed_l1: TransformedWeights,
    transformed_l2: TransformedWeights,
    symm_buffer: MegaMoEBf16Nvfp4SymmBuffer,
) -> Callable[[], None]:
    reduced_output = None
    if not (
        symm_buffer._frontend.config.in_kernel_fc2_reduce
        or symm_buffer._frontend.config.use_custom_finalize
    ):
        ensure_not_capturing("launch thunk output allocation")
        # Keep this raw-core thunk compute-only while sharing the Tensor signature.
        reduced_output = torch.empty(
            (0, symm_buffer.hidden),
            dtype=torch.bfloat16,
            device=symm_buffer.x.device,
        )
    fc1_alpha, fc2_alpha, fc1_norm_const = symm_buffer._resolved_epilogue_tensors()
    return symm_buffer._frontend.make_launch_thunk(
        MegaMoEBf16Nvfp4Inputs(
            symm_buffer.x,
            symm_buffer.topk_idx,
            symm_buffer.topk_weights,
            transformed_l1[0],
            transformed_l1[1],
            fc1_alpha,
            transformed_l2[0],
            transformed_l2[1],
            fc2_alpha,
            symm_buffer.kernel_combine_output,
            reduced_output,
            fc1_norm_const=fc1_norm_const,
        )
    )


__all__ = [
    "MegaMoEBf16Nvfp4Config",
    "MegaMoEBf16Nvfp4Frontend",
    "MegaMoEBf16Nvfp4Inputs",
    "MegaMoEBf16Nvfp4SymmBuffer",
    "TransformedWeights",
    "bf16_nvfp4_mega_launch_thunk",
    "bf16_nvfp4_mega_moe",
    "get_symm_buffer_for_bf16_nvfp4_mega_moe",
    "init_dist",
]
