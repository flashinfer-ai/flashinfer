"""Lazy-compile mixed MXFP8-weight/BF16-activation MegaMoE API."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Tuple

import torch

from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.comm import (
    _CompiledMega,
    _compute_peer_offsets,
    bootstrap_dist,
    ensure_not_capturing,
    free_sym_tensor,
    resolve_gate_up_clamp,
    sym_zeros,
)

MixedKind = Literal["bf16_mxfp8_e4m3", "bf16_mxfp8_e5m2"]
TransformedWeights = Tuple[torch.Tensor, torch.Tensor]

_KIND_TO_DTYPE = {
    "bf16_mxfp8_e4m3": torch.float8_e4m3fn,
    "bf16_mxfp8_e5m2": torch.float8_e5m2,
}


@dataclass(frozen=True)
class MegaMoEBf16Mxfp8Config:
    rank: int
    world_size: int
    num_tokens_per_rank: int
    num_topk: int
    num_total_experts: int
    hidden: int
    intermediate: int
    kind: MixedKind = "bf16_mxfp8_e4m3"
    mma_tiler_mnk: Tuple[int, int, int] = (256, 128, 128)
    transform_buffer: Literal["smem", "tmem"] = "tmem"
    accumulator_overlap: bool = False
    transform_k_tile: Literal[64, 128] = 128
    cluster_shape_mnk: Tuple[int, int, int] = (2, 1, 1)
    use_2cta_instrs: bool = True
    load_balance_mode: Literal["static", "atomic_counter"] = "static"
    group_hint: Optional[int] = None
    clc_bundle_size: Optional[int] = None
    num_sched_stages: Optional[int] = 2
    num_activation_stages: Optional[int] = dataclasses.field(default=None, kw_only=True)
    runtime_mma_split: bool = dataclasses.field(default=False, kw_only=True)
    direct_bf16_cvt: bool = dataclasses.field(default=True, kw_only=True)
    num_weight_stages: Optional[int] = dataclasses.field(default=None, kw_only=True)
    flag_batch: int = 1
    epi_flag_batch: Tuple[int, int] = (1, 1)
    enable_in_kernel_fc2_reduce: bool = False
    in_kernel_fc2_reduce: bool = False
    use_persistent_finalize_kernel: bool = dataclasses.field(
        default=False, kw_only=True
    )
    use_custom_finalize: bool = dataclasses.field(default=False, kw_only=True)
    token_back_mode: Literal["epi_warps", "reuse_dispatch_warps"] = "epi_warps"
    gate_up_clamp: Optional[float] = None
    enable_iket: bool = False
    batch_invariant: bool = dataclasses.field(default=False, kw_only=True)
    activation: str = dataclasses.field(default="swiglu", kw_only=True)
    swiglu_alpha: Optional[float] = dataclasses.field(default=None, kw_only=True)
    swiglu_beta: Optional[float] = dataclasses.field(default=None, kw_only=True)
    situ_beta: Optional[float] = dataclasses.field(default=None, kw_only=True)
    situ_linear_beta: Optional[float] = dataclasses.field(default=None, kw_only=True)

    @property
    def persistent_finalize_enabled(self) -> bool:
        return (
            self.use_persistent_finalize_kernel
            and not self.in_kernel_fc2_reduce
            and not self.use_custom_finalize
        )

    def __post_init__(self) -> None:
        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.a16_batch_invariant import (
            validate_a16_batch_invariant,
        )

        validate_a16_batch_invariant(self)
        if not self.batch_invariant and (
            self.activation != "swiglu"
            or any(
                v is not None
                for v in (
                    self.swiglu_alpha,
                    self.swiglu_beta,
                    self.situ_beta,
                    self.situ_linear_beta,
                )
            )
        ):
            raise ValueError("W8A16 activation variants require batch_invariant=True")
        if self.kind not in _KIND_TO_DTYPE:
            raise ValueError(f"unsupported mixed weight kind {self.kind!r}.")
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("rank must be in [0, world_size).")
        if self.num_tokens_per_rank <= 0 or not 1 <= self.num_topk <= 32:
            raise ValueError(
                "num_tokens_per_rank must be positive and top-k in [1, 32]."
            )
        if self.num_total_experts % self.world_size:
            raise ValueError("num_total_experts must be divisible by world_size.")
        if self.hidden <= 0 or self.hidden % 32 or self.intermediate <= 0:
            raise ValueError(
                "hidden must be divisible by 32 and intermediate positive."
            )
        if self.intermediate % 64:
            raise ValueError("intermediate must be divisible by 64.")
        if self.cluster_shape_mnk != (2, 1, 1) or not self.use_2cta_instrs:
            raise ValueError("mixed MegaMoE requires two-CTA cluster (2, 1, 1).")
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_mxfp8_bf16_glu.kernel_mxfp8_bf16_glu_fc12 import (
            Sm100SwapABMxfp8Bf16Fc12Kernel,
        )

        _VALID_IMPLS = Sm100SwapABMxfp8Bf16Fc12Kernel._SupportedImplementationConfigs
        if (
            self.mma_tiler_mnk,
            self.transform_buffer,
            self.accumulator_overlap,
            self.transform_k_tile,
        ) not in _VALID_IMPLS:
            raise ValueError("unsupported mixed MXFP8/BF16 implementation tuple.")
        if self.token_back_mode not in ("epi_warps", "reuse_dispatch_warps"):
            raise ValueError(
                "mixed MegaMoE does not support standalone token-back warps."
            )
        if self.in_kernel_fc2_reduce and not self.enable_in_kernel_fc2_reduce:
            raise ValueError(
                "in_kernel_fc2_reduce knob selected without enable_in_kernel_fc2_reduce."
            )
        if self.use_custom_finalize and (
            self.enable_in_kernel_fc2_reduce or self.in_kernel_fc2_reduce
        ):
            raise ValueError(
                "use_custom_finalize requires in_kernel_fc2_reduce to be disabled."
            )
        if self.use_custom_finalize and self.use_persistent_finalize_kernel:
            raise ValueError(
                "use_custom_finalize and use_persistent_finalize_kernel cannot be used together."
            )
        if self.load_balance_mode not in ("static", "atomic_counter"):
            raise ValueError("unsupported load_balance_mode.")
        if self.num_activation_stages is not None and self.num_activation_stages < 2:
            raise ValueError("num_activation_stages must be at least 2.")

    @property
    def num_experts_per_rank(self) -> int:
        return self.num_total_experts // self.world_size

    @property
    def weight_dtype(self) -> torch.dtype:
        return _KIND_TO_DTYPE[self.kind]


def _validate_num_valid_tokens(num_valid_tokens: Optional[torch.Tensor]) -> None:
    if num_valid_tokens is None:
        raise ValueError(
            "use_persistent_finalize_kernel requires a caller-owned "
            "live-token count; pass num_valid_tokens_tensor= to "
            "get_symm_buffer_for_bf16_mxfp8_mega_moe()."
        )
    if (
        not num_valid_tokens.is_cuda
        or num_valid_tokens.dtype != torch.int32
        or tuple(num_valid_tokens.shape) != (1,)
    ):
        raise ValueError("num_valid_tokens must be a CUDA int32 tensor of shape (1,).")


@dataclass
class MegaMoEBf16Mxfp8Inputs:
    activation: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_weight_sf: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_sf: torch.Tensor
    output_activation: torch.Tensor
    num_valid_tokens: Optional[torch.Tensor] = None


class MegaMoEBf16Mxfp8Frontend:
    def __init__(self, config: MegaMoEBf16Mxfp8Config) -> None:
        self._config = config
        self._mega_key: Optional[tuple] = None
        self._mega: Optional[_CompiledMega] = None
        self._compile_prepare: Optional[dict] = None

    @property
    def config(self) -> MegaMoEBf16Mxfp8Config:
        return self._config

    @property
    def batch_invariant_fingerprint(self) -> Optional[str]:
        if not self.config.batch_invariant:
            return None
        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.a16_batch_invariant import (
            a16_batch_invariant_fingerprint,
        )

        return a16_batch_invariant_fingerprint(self.config)

    def _release_workspace(self) -> None:
        if self._mega is not None:
            ensure_not_capturing("workspace release (symmetric-heap free)")
            free_sym_tensor(self._mega.shared_workspace)
        self._mega = None
        self._mega_key = None
        self._compile_prepare = None

    def release(self) -> None:
        self._release_workspace()
        self._mega = None
        self._mega_key = None

    def apply_knobs(self, knobs: dict) -> None:
        """Apply mixed MegaMoE tuning knobs and invalidate the compiled kernel."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuner import (
            describe_invalid_knobs,
            is_valid_bf16_mxfp8_for_config,
            with_checked_knobs,
        )

        if not is_valid_bf16_mxfp8_for_config(self.config, knobs):
            raise ValueError(
                f"unsupported mixed MegaMoE knobs {knobs}: "
                f"{describe_invalid_knobs(self.config, knobs, is_valid_bf16_mxfp8_for_config)}."
            )
        new_config = with_checked_knobs(self._config, knobs)
        if new_config != self._config:
            ensure_not_capturing("apply_knobs (config change)")
            self.release()
            self._config = new_config

    @staticmethod
    def _to_cute(tensor: torch.Tensor, *, static_layout: bool = False):
        import cutlass.torch as cutlass_torch

        result = cutlass_torch.from_dlpack(tensor, assumed_align=16)
        if static_layout:
            return result
        return result.mark_layout_dynamic(
            leading_dim=cutlass_torch.get_leading_dim(tensor)
        )

    def _compile_key(self) -> tuple:
        # rank is excluded: the kernel takes it at run time (SymBufferHost.rank_idx).
        return dataclasses.astuple(dataclasses.replace(self._config, rank=0))

    def _validate(self, inputs: MegaMoEBf16Mxfp8Inputs, num_tokens: int) -> None:
        c = self.config
        e = c.num_experts_per_rank
        if not 0 <= num_tokens <= c.num_tokens_per_rank:
            raise ValueError("num_tokens exceeds workspace capacity.")
        expected = (
            (
                "activation",
                inputs.activation,
                (c.num_tokens_per_rank, c.hidden),
                torch.bfloat16,
            ),
            (
                "topk_idx",
                inputs.topk_idx,
                (c.num_tokens_per_rank, c.num_topk),
                torch.int64,
            ),
            (
                "topk_weights",
                inputs.topk_weights,
                (c.num_tokens_per_rank, c.num_topk),
                torch.float32,
            ),
            (
                "fc1_weight",
                inputs.fc1_weight,
                (e, c.hidden, 2 * c.intermediate),
                c.weight_dtype,
            ),
            (
                "fc2_weight",
                inputs.fc2_weight,
                (e, c.intermediate, c.hidden),
                c.weight_dtype,
            ),
        )
        for name, tensor, shape, dtype in expected:
            if (
                not tensor.is_cuda
                or tuple(tensor.shape) != shape
                or tensor.dtype != dtype
            ):
                raise ValueError(f"{name} must be CUDA {dtype} with shape {shape}.")
        for name, tensor in (
            ("fc1_weight_sf", inputs.fc1_weight_sf),
            ("fc2_weight_sf", inputs.fc2_weight_sf),
        ):
            output_features, reduction_features = (
                (2 * c.intermediate, c.hidden)
                if name == "fc1_weight_sf"
                else (c.hidden, c.intermediate)
            )
            expected_storage = (
                ((output_features + 127) // 128)
                * 128
                * (((reduction_features // 32) + 3) // 4)
                * 4
            )
            if (
                not tensor.is_cuda
                or tensor.dtype != torch.float8_e8m0fnu
                or tuple(tensor.shape) != (e, expected_storage)
            ):
                raise ValueError(
                    f"{name} must be CUDA E8M0FNU with shape ({e}, {expected_storage})."
                )
        if (
            not inputs.output_activation.is_cuda
            or inputs.output_activation.dtype != torch.bfloat16
            or tuple(inputs.output_activation.shape)
            != (c.num_tokens_per_rank, c.hidden)
        ):
            raise ValueError(
                "output_activation has an invalid mixed MegaMoE shape or dtype."
            )
        if c.persistent_finalize_enabled:
            _validate_num_valid_tokens(inputs.num_valid_tokens)

    def _runtime_kwargs(
        self, inputs: MegaMoEBf16Mxfp8Inputs, mega: _CompiledMega
    ) -> dict:
        import cuda.bindings.driver as cuda
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.comm.sym_buffer import (
            SymBufferHost,
        )

        return {
            "activation": self._to_cute(inputs.activation),
            "topk_idx": self._to_cute(inputs.topk_idx),
            "topk_weights": self._to_cute(inputs.topk_weights),
            "fc1_weight": self._to_cute(inputs.fc1_weight),
            "fc1_weight_sf": self._to_cute(inputs.fc1_weight_sf),
            "fc2_weight": self._to_cute(inputs.fc2_weight),
            "fc2_weight_sf": self._to_cute(inputs.fc2_weight_sf),
            "output_activation": self._to_cute(inputs.output_activation),
            "local_workspace": self._to_cute(mega.local_workspace, static_layout=True),
            "shared_workspace": self._to_cute(
                mega.shared_workspace, static_layout=True
            ),
            "peer_rank_ptr_mapper_host": SymBufferHost(
                base_addr=mega.symmetric_base,
                offsets=tuple(mega.peer_offsets_list),
                rank_idx=self.config.rank,
                num_max_ranks=self.config.world_size,
            ),
            "stream": cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            "num_valid_tokens": (
                self._to_cute(
                    inputs.num_valid_tokens,
                    static_layout=True,
                )
                if self.config.persistent_finalize_enabled
                else None
            ),
        }

    def _ensure_compiled(self, inputs: MegaMoEBf16Mxfp8Inputs) -> _CompiledMega:
        key = self._compile_key()
        if (
            self._mega is not None
            and self._mega_key == key
            and self._mega.compiled is not None
        ):
            return self._mega
        if self._compile_prepare is None:
            prepared = self._prepare_compile_local()
            self._release_workspace()
            self._compile_prepare = prepared
            self._allocate_compile_local()
            self._prepare_compile_symmetric()
        return self._compile_prepared(inputs)

    def prepare_tuning_local(self, knobs, *, config_overrides=None):
        """Validate a candidate and construct its kernel without allocating storage."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuner import (
            with_checked_knobs,
        )

        trial = type(self)(with_checked_knobs(self.config, knobs))
        overrides = dict(config_overrides or {})
        if "gate_up_clamp" in overrides and hasattr(trial, "set_gate_up_clamp"):
            trial.set_gate_up_clamp(overrides.pop("gate_up_clamp"))
        if overrides:
            trial._config = dataclasses.replace(trial.config, **overrides)
        trial._compile_prepare = trial._prepare_compile_local()
        return trial

    def prepare_tuning_release(self, prepared):
        """Release old storage collectively before allocating candidate scratch."""
        if type(prepared) is not type(self):
            raise TypeError("incompatible MegaMoE tuning preparation")
        self._release_workspace()
        self.__dict__.update(prepared.__dict__)

    def prepare_tuning_allocate_local(self, prepared):
        """Allocate only local scratch; peers agree before symmetric allocation."""
        self._allocate_compile_local()

    def prepare_tuning_collective(self, prepared):
        """Allocate symmetric storage after every rank has local scratch."""
        self._prepare_compile_symmetric()

    def _prepare_compile_local(self):
        from flashinfer.moe_ep.core.validation.common import (
            validate_bf16_mxfp8_cutedsl_cuda,
        )

        validate_bf16_mxfp8_cutedsl_cuda()
        ensure_not_capturing("cute.compile + symmetric-heap allocation")
        import cutlass
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_mxfp8_bf16_glu.epilogue_mxfp8_bf16 import (
            EpilogueTokenTile,
        )
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_mxfp8_bf16_glu.megamoe_kernel_mxfp8_bf16 import (
            Sm100MegaMoEMxfp8Bf16Kernel,
        )
        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.activation_batch_invariant import (
            batch_invariant_activation,
        )

        c = self.config
        cluster_size = c.cluster_shape_mnk[0] * c.cluster_shape_mnk[1]
        max_active_clusters = max(
            1,
            torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            // cluster_size,
        )
        kernel = Sm100MegaMoEMxfp8Bf16Kernel(
            mma_tiler_mnk=c.mma_tiler_mnk,
            cluster_shape_mnk=c.cluster_shape_mnk,
            use_2cta_instrs=True,
            group_hint=c.group_hint or max_active_clusters,
            token_padding_block=EpilogueTokenTile,
            load_balance_mode=c.load_balance_mode,
            static_expert_shape=(c.num_experts_per_rank, 2 * c.intermediate, c.hidden),
            force_static_sched=True,
            clc_bundle_size=c.clc_bundle_size,
            num_sched_stages=c.num_sched_stages,
            num_activation_stages=c.num_activation_stages,
            runtime_mma_split=c.runtime_mma_split,
            direct_bf16_cvt=c.direct_bf16_cvt,
            num_weight_stages=c.num_weight_stages,
            transform_buffer=c.transform_buffer,
            accumulator_overlap=c.accumulator_overlap,
            transform_k_tile=c.transform_k_tile,
            ab_dtype=cutlass.BFloat16,
            world_size=c.world_size,
            local_rank=c.rank,
            num_topk=c.num_topk,
            max_tokens_per_rank=c.num_tokens_per_rank,
            hidden=c.hidden,
            fc2_in_kernel_topk_reduce=c.in_kernel_fc2_reduce,
            skip_topk_reduce=c.use_custom_finalize,
            topk_reduce_persistent=c.persistent_finalize_enabled,
            token_back_by_dispatch=c.token_back_mode == "reuse_dispatch_warps",
            token_back_mode=c.token_back_mode,
            epi_flag_batch=c.epi_flag_batch,
            flag_batch=c.flag_batch,
            gate_up_clamp=c.gate_up_clamp,
            apply_topk_in_fc1=True,
            generate_c=False,
            use_stg_fc1=False,
            batch_invariant=c.batch_invariant,
            batch_invariant_activation=(
                batch_invariant_activation(c, family="bf16")
                if c.batch_invariant
                else None
            ),
        )
        local_bytes, shared_bytes = kernel.get_workspace_sizes()
        return dict(
            key=self._compile_key(),
            kernel=kernel,
            local_bytes=local_bytes,
            shared_bytes=shared_bytes,
            max_active_clusters=max_active_clusters,
        )

    def _allocate_compile_local(self):
        p = self._compile_prepare
        if p is None:
            raise RuntimeError("missing local MegaMoE preparation")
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
            raise RuntimeError("missing local MegaMoE preparation")
        shared_workspace = sym_zeros((p["shared_bytes"],), torch.uint8)
        # Retain ownership even if peer mapping or compilation subsequently fails.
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

    def _compile_prepared(self, inputs: MegaMoEBf16Mxfp8Inputs) -> _CompiledMega:
        import cutlass.cute as cute

        p, mega = self._compile_prepare, self._mega
        if p is None or mega is None:
            raise RuntimeError("missing symmetric MegaMoE preparation")
        kwargs = self._runtime_kwargs(inputs, mega)
        kwargs["max_active_clusters"] = p["max_active_clusters"]
        if self.config.enable_iket:
            kwargs["options"] = "iket"
        mega.compiled = cute.compile(mega.kernel, **kwargs)
        self._mega_key = p["key"]
        self._compile_prepare = None
        return mega

    def run(
        self,
        inputs: MegaMoEBf16Mxfp8Inputs,
        *,
        num_tokens: Optional[int] = None,
        sync: bool = False,
    ) -> torch.Tensor:
        n = inputs.activation.shape[0] if num_tokens is None else num_tokens
        self._validate(inputs, n)
        mega = self._ensure_compiled(inputs)
        key = (
            inputs.activation.data_ptr(),
            inputs.topk_idx.data_ptr(),
            inputs.topk_weights.data_ptr(),
            inputs.fc1_weight.data_ptr(),
            inputs.fc1_weight_sf.data_ptr(),
            inputs.fc2_weight.data_ptr(),
            inputs.fc2_weight_sf.data_ptr(),
            inputs.output_activation.data_ptr(),
            None
            if inputs.num_valid_tokens is None
            else inputs.num_valid_tokens.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if mega.launch_key != key:
            mega.launch_kwargs = self._runtime_kwargs(inputs, mega)
            mega.launch_key = key
        if self.config.in_kernel_fc2_reduce:
            inputs.output_activation.zero_()
        if self.config.batch_invariant and self.config.use_custom_finalize:
            self.custom_finalize_workspace()[0].zero_()
        mega.compiled(**mega.launch_kwargs)
        if sync and not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
        return inputs.output_activation[:n]

    def custom_finalize_workspace(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """Return the zero-copy per-route partials and their canonical root descriptor."""
        if not self.config.use_custom_finalize:
            raise RuntimeError("custom finalize mode is not enabled")
        mega = self._mega
        if mega is None or mega.compiled is None:
            raise RuntimeError(
                "custom finalize workspace is unavailable before compilation"
            )
        descriptor = mega.kernel.topk_reduce_input_region()
        root = mega.shared_workspace
        byte_offset = int(descriptor["byte_offset"])
        nbytes = int(descriptor["nbytes"])
        raw = root.narrow(0, byte_offset, nbytes)
        partials = raw.view(torch.bfloat16).view(tuple(descriptor["shape"]))
        if partials.data_ptr() != root.data_ptr() + byte_offset:
            raise RuntimeError("borrowed combine view does not match its root offset")
        if partials.data_ptr() % int(descriptor["alignment"]):
            raise RuntimeError("borrowed combine view violates canonical alignment")
        return partials, root, dict(descriptor)

    def make_launch_thunk(self, inputs: MegaMoEBf16Mxfp8Inputs) -> Callable[[], Any]:
        self._validate(inputs, inputs.activation.shape[0])
        mega = self._ensure_compiled(inputs)
        kwargs = self._runtime_kwargs(inputs, mega)
        if self.config.in_kernel_fc2_reduce:
            return lambda: (inputs.output_activation.zero_(), mega.compiled(**kwargs))
        if self.config.batch_invariant and self.config.use_custom_finalize:
            partials = self.custom_finalize_workspace()[0]
            return lambda: (partials.zero_(), mega.compiled(**kwargs))
        return lambda: mega.compiled(**kwargs)


@dataclass
class MegaMoEBf16Mxfp8SymmBuffer:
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
    output_activation: torch.Tensor
    # Borrowed, caller-owned; never written or freed here.
    num_valid_tokens: Optional[torch.Tensor] = dataclasses.field(
        default=None, kw_only=True
    )
    _frontend: MegaMoEBf16Mxfp8Frontend
    _sym_roots: list[torch.Tensor] = field(default_factory=list)
    _destroyed: bool = False
    _unfinalized_route_map: Optional[torch.Tensor] = None
    _unfinalized_weights: Optional[torch.Tensor] = None

    def destroy(self) -> None:
        if not self._destroyed:
            self._unfinalized_route_map = None
            self._unfinalized_weights = None
            self._frontend.release()
            for root in self._sym_roots:
                free_sym_tensor(root)
            self._sym_roots.clear()
            self._destroyed = True


def init_dist() -> Tuple[int, int]:
    _, rank, world_size, _ = bootstrap_dist()
    return rank, world_size


def get_symm_buffer_for_bf16_mxfp8_mega_moe(
    num_total_experts: int,
    num_max_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    rank: int,
    world_size: int,
    *,
    kind: MixedKind = "bf16_mxfp8_e4m3",
    gate_up_clamp: Optional[float] = None,
    enable_in_kernel_fc2_reduce: bool = False,
    use_persistent_finalize_kernel: bool = False,
    use_custom_finalize: bool = False,
    num_valid_tokens_tensor: Optional[torch.Tensor] = None,
    knobs: Optional[dict] = None,
    batch_invariant: bool = False,
    activation: str = "swiglu",
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
) -> MegaMoEBf16Mxfp8SymmBuffer:
    """
    ``use_persistent_finalize_kernel`` forwards the actual token count to the
    standalone top-k reducer, and requires ``num_valid_tokens_tensor``: a
    caller-owned CUDA int32 ``(1,)`` tensor holding the live count. It is
    ignored when that reducer is not used
    """
    from flashinfer.moe_ep.core.validation.common import (
        validate_bf16_mxfp8_cutedsl_cuda,
    )

    validate_bf16_mxfp8_cutedsl_cuda()
    # Not gated on in_kernel_fc2_reduce: knobs may flip that off later and the
    # buffer cannot acquire a caller tensor after allocation.
    if use_persistent_finalize_kernel:
        _validate_num_valid_tokens(num_valid_tokens_tensor)
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.knob_cache import (
        resolve_knobs,
    )
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuner import (
        describe_invalid_knobs,
        is_valid_bf16_mxfp8_for_config,
        with_checked_knobs,
    )

    if knobs is None:
        knobs, _ = resolve_knobs(
            dtype=kind,
            world_size=world_size,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_total_experts,
            topk=num_topk,
            max_tokens=num_max_tokens,
            enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
            use_custom_finalize=use_custom_finalize,
            batch_invariant=batch_invariant,
            apply_routing_weights_before_fc2=batch_invariant,
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            gate_up_clamp=gate_up_clamp,
        )
    config = MegaMoEBf16Mxfp8Config(
        rank=rank,
        world_size=world_size,
        num_tokens_per_rank=num_max_tokens,
        num_topk=num_topk,
        num_total_experts=num_total_experts,
        hidden=hidden,
        intermediate=intermediate,
        kind=kind,
        gate_up_clamp=resolve_gate_up_clamp(
            gate_up_clamp=gate_up_clamp, activation_clamp=None
        ),
        enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
        use_persistent_finalize_kernel=use_persistent_finalize_kernel,
        use_custom_finalize=use_custom_finalize,
        batch_invariant=batch_invariant,
        activation=activation,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )
    knobs = knobs or {}
    if not is_valid_bf16_mxfp8_for_config(config, knobs):
        raise ValueError(
            f"unsupported mixed MegaMoE knobs {knobs}: "
            f"{describe_invalid_knobs(config, knobs, is_valid_bf16_mxfp8_for_config)}."
        )
    config = with_checked_knobs(config, knobs)

    x = sym_zeros((num_max_tokens, hidden), torch.bfloat16)
    topk_idx = sym_zeros((num_max_tokens, num_topk), torch.int64)
    topk_idx.fill_(-1)
    topk_weights = sym_zeros((num_max_tokens, num_topk), torch.float32)
    output_activation = sym_zeros((num_max_tokens, hidden), torch.bfloat16)
    return MegaMoEBf16Mxfp8SymmBuffer(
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
        output_activation,
        MegaMoEBf16Mxfp8Frontend(config),
        [x, topk_idx, topk_weights, output_activation],
        num_valid_tokens=num_valid_tokens_tensor,
    )


def bf16_mxfp8_mega_moe(
    y: Optional[torch.Tensor],
    transformed_l1: TransformedWeights,
    transformed_l2: TransformedWeights,
    symm_buffer: MegaMoEBf16Mxfp8SymmBuffer,
    *,
    num_tokens: Optional[int] = None,
    gate_up_clamp: Optional[float] = None,
    fast_math: bool = True,
    sync: bool = False,
) -> Optional[torch.Tensor]:
    del fast_math
    if symm_buffer._destroyed:
        raise RuntimeError("symm_buffer.destroy() was already called.")
    n = symm_buffer.num_max_tokens if num_tokens is None else num_tokens
    if y is not None and (
        y.shape != (n, symm_buffer.hidden) or y.dtype != torch.bfloat16
    ):
        raise ValueError(f"y must be bfloat16 with shape ({n}, {symm_buffer.hidden}).")
    if (
        gate_up_clamp is not None
        and gate_up_clamp != symm_buffer._frontend.config.gate_up_clamp
    ):
        raise ValueError("gate_up_clamp is fixed when the mixed workspace is created.")
    result = symm_buffer._frontend.run(
        MegaMoEBf16Mxfp8Inputs(
            symm_buffer.x,
            symm_buffer.topk_idx,
            symm_buffer.topk_weights,
            transformed_l1[0],
            transformed_l1[1],
            transformed_l2[0],
            transformed_l2[1],
            symm_buffer.output_activation,
            symm_buffer.num_valid_tokens,
        ),
        num_tokens=n,
        sync=False,
    )
    out = result
    if y is not None:
        y.copy_(out)

    if sync and not torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()

    # Return the inplace zero-copy result if y is None
    return out if y is None else None


def _create_dummy_weights(
    num_local_experts: int,
    hidden: int,
    intermediate: int,
    generator: torch.Generator,
    *,
    kind: MixedKind,
) -> Tuple[TransformedWeights, TransformedWeights]:
    """Random MXFP8 weights + swizzled SF for local smoke scripts."""
    from .kernel_helpers import (
        Mxfp8BlockSize,
        _stack_byte_reinterpretable_tensors,
        ceil_div,
        to_blocked,
    )

    Mxfp8ScaleDtype = torch.float8_e8m0fnu

    def _make_fp8_tensor(generator, shape, data_dtype):
        count = 1
        for size in shape:
            count *= size
        if data_dtype == torch.float8_e4m3fn:
            codes = torch.randint(0, 254, (count,), device="cuda", generator=generator)
            codes = torch.where(codes < 127, codes, codes + 1)
        else:
            codes = torch.randint(0, 248, (count,), device="cuda", generator=generator)
            codes = torch.where(codes < 124, codes, codes + 4)
        return codes.to(torch.uint8).view(data_dtype).reshape(shape)

    def _make_e8m0_scale_tensor(generator, rows, cols, blocksize):
        values = torch.rand(
            rows, ceil_div(cols, blocksize), device="cuda", generator=generator
        )
        return torch.where(values < 0.8, 127, 128).to(torch.uint8).view(Mxfp8ScaleDtype)

    data_dtype = _KIND_TO_DTYPE[kind]

    fc1_out = 2 * intermediate
    hidden_sf_cols = ceil_div(hidden, Mxfp8BlockSize)
    intermediate_sf_cols = ceil_div(intermediate, Mxfp8BlockSize)

    fc1_weight = (
        _make_fp8_tensor(
            generator,
            (num_local_experts, hidden, fc1_out),
            data_dtype,
        )
        .transpose(-1, -2)
        .contiguous()
        .transpose(-1, -2)
    )
    fc1_weight_sf_plain = _make_e8m0_scale_tensor(
        generator,
        num_local_experts * fc1_out,
        hidden,
        blocksize=Mxfp8BlockSize,
    ).reshape(num_local_experts, fc1_out, hidden_sf_cols)
    fc1_sf_swizzled = [
        to_blocked(fc1_weight_sf_plain[e]) for e in range(num_local_experts)
    ]
    fc1_flat_sf_size = fc1_sf_swizzled[0].numel()
    fc1_weight_sf = _stack_byte_reinterpretable_tensors(fc1_sf_swizzled, dim=0).view(
        num_local_experts, fc1_flat_sf_size
    )

    fc2_weight = (
        _make_fp8_tensor(
            generator,
            (num_local_experts, intermediate, hidden),
            data_dtype,
        )
        .transpose(-1, -2)
        .contiguous()
        .transpose(-1, -2)
    )
    fc2_weight_sf_plain = _make_e8m0_scale_tensor(
        generator,
        num_local_experts * hidden,
        intermediate,
        blocksize=Mxfp8BlockSize,
    ).reshape(num_local_experts, hidden, intermediate_sf_cols)
    fc2_sf_swizzled = [
        to_blocked(fc2_weight_sf_plain[e]) for e in range(num_local_experts)
    ]
    fc2_flat_sf_size = fc2_sf_swizzled[0].numel()
    fc2_weight_sf = _stack_byte_reinterpretable_tensors(fc2_sf_swizzled, dim=0).view(
        num_local_experts, fc2_flat_sf_size
    )

    return (fc1_weight, fc1_weight_sf), (fc2_weight, fc2_weight_sf)


def create_dummy_inputs(
    rank: int,
    world_size: int,
    num_total_experts: int,
    num_max_tokens: int,
    num_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    *,
    kind: MixedKind = "bf16_mxfp8_e4m3",
    gate_up_clamp: Optional[float] = None,
    enable_in_kernel_fc2_reduce: bool = False,
    use_persistent_finalize_kernel: bool = False,
    num_valid_tokens_tensor: Optional[torch.Tensor] = None,
    knobs: Optional[dict] = None,
    seed: int = 0,
) -> tuple[
    torch.Tensor,
    TransformedWeights,
    TransformedWeights,
    MegaMoEBf16Mxfp8SymmBuffer,
]:
    """Allocate symm buffer, MXFP8 weights, and stage BF16 activations + routing."""
    if num_tokens < 0 or num_tokens > num_max_tokens:
        raise ValueError(
            f"num_tokens must be in [0, {num_max_tokens}], got {num_tokens}."
        )

    num_local_experts = num_total_experts // world_size
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + rank)

    symm_buffer = get_symm_buffer_for_bf16_mxfp8_mega_moe(
        num_total_experts,
        num_max_tokens,
        num_topk,
        hidden,
        intermediate,
        rank,
        world_size,
        kind=kind,
        gate_up_clamp=resolve_gate_up_clamp(
            gate_up_clamp=gate_up_clamp, activation_clamp=None
        ),
        enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
        use_persistent_finalize_kernel=use_persistent_finalize_kernel,
        num_valid_tokens_tensor=num_valid_tokens_tensor,
        knobs=knobs,
    )

    transformed_l1, transformed_l2 = _create_dummy_weights(
        num_local_experts,
        hidden,
        intermediate,
        gen,
        kind=kind,
    )

    activation = torch.randn(
        (num_tokens, hidden),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    scores = torch.randn(
        num_tokens,
        num_total_experts,
        device="cuda",
        dtype=torch.float32,
        generator=gen,
    )
    topk_weights, topk_idx = torch.topk(
        scores,
        num_topk,
        dim=-1,
        largest=True,
        sorted=False,
    )

    symm_buffer.x[:num_tokens].copy_(activation)
    symm_buffer.topk_idx[:num_tokens].copy_(topk_idx.to(torch.int64))
    # Mask pad rows (and stale routes from a previous larger staging): the
    # launch covers the full buffer and relies on topk_idx[n:] == -1.
    symm_buffer.topk_idx[num_tokens:].fill_(-1)
    symm_buffer.topk_weights[:num_tokens].copy_(topk_weights.to(torch.float32))

    y = torch.empty(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    return y, transformed_l1, transformed_l2, symm_buffer


def bf16_mxfp8_mega_launch_thunk(
    transformed_l1: TransformedWeights,
    transformed_l2: TransformedWeights,
    symm_buffer: MegaMoEBf16Mxfp8SymmBuffer,
) -> Callable[[], None]:
    launch = symm_buffer._frontend.make_launch_thunk(
        MegaMoEBf16Mxfp8Inputs(
            symm_buffer.x,
            symm_buffer.topk_idx,
            symm_buffer.topk_weights,
            transformed_l1[0],
            transformed_l1[1],
            transformed_l2[0],
            transformed_l2[1],
            symm_buffer.output_activation,
            symm_buffer.num_valid_tokens,
        )
    )
    return launch


__all__ = [
    "MegaMoEBf16Mxfp8Config",
    "MegaMoEBf16Mxfp8Frontend",
    "MegaMoEBf16Mxfp8Inputs",
    "MegaMoEBf16Mxfp8SymmBuffer",
    "TransformedWeights",
    "create_dummy_inputs",
    "get_symm_buffer_for_bf16_mxfp8_mega_moe",
    "init_dist",
    "bf16_mxfp8_mega_launch_thunk",
    "bf16_mxfp8_mega_moe",
]
