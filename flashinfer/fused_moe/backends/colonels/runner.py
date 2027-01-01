import math
from dataclasses import asdict
from functools import partial
from typing import ClassVar

from ...api import ActivationConfig

import torch

from ....autotuner import DynamicTensorSpec, TuningConfig, is_in_profile_measurement
from ....tllm_utils import delay_kernel
from ....utils import ceil_div, get_device_sm_count, resolve_enable_pdl
from ...api import (
    ClampedReLU2,
    ColonelsBf16Config,
    ColonelsFp8BlockConfig,
    QuantFormat,
    ReLU2,
    RoutingInputMode,
    RoutingMethodType,
    SwiGLU,
)
from ...runners import MoERunner, _validate_logits_inputs, _validate_prerouted_inputs
from ...shared.tuning import make_repeating_tensor_initializer, moe_topk_ids_init
from ...utils import make_hybrid_bucket_mapper, map_to_hybrid_bucket
from .activations import activation_kind
from .catalog import GEMV_MAX_BATCH_SIZE
from .tactics import ColonelsTactic, get_colonels_tactics


def _tuning_logits(shape, dtype, device, *, source):
    # A real batch is useful at its own size. Slicing a dummy prefill to tune
    # decode, or repeating a single row, can misrepresent expert reuse.
    tokens, experts = shape
    if tokens == len(source) and (
        tokens == 1 or not torch.equal(source, source[:1].expand_as(source))
    ):
        return source

    # Draw expert popularity once per batch. Exponential weights normalized
    # across experts follow Dirichlet(1). Independent Gumbel noise per token
    # gives weighted top-k sampling without replacement.
    generator = torch.Generator(device=device).manual_seed(0)
    popularity = torch.empty(experts, device=device, dtype=torch.float32)
    noise = torch.empty(shape, device=device, dtype=torch.float32)
    popularity.exponential_(generator=generator)
    noise.exponential_(generator=generator)
    # The log ratio is logistic. Keep unit variance for biased routing.
    return (popularity / noise).log_().mul_(math.sqrt(3) / math.pi).to(dtype)


class _Inputs(list):
    def __init__(self, tensors, tuning_config):
        super().__init__(tensors)
        self.tuning_config = tuning_config


class ColonelsRunner(MoERunner):
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
        RoutingInputMode.FromLogits,
    )
    supports_fused_shared_experts = True
    _backend_config: ClassVar[type]
    _dtype: ClassVar[torch.dtype]
    _tuning_input_idx: ClassVar[tuple[int, ...]] = (0, 1, 2, 3)
    _tuning_dim_idx: ClassVar[tuple[int, ...]] = (0, 0, 0, 0)

    def __init__(self, config, device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        major, minor = torch.cuda.get_device_capability(self.device)
        self.arch = major * 10 + minor
        self._enable_pdl = resolve_enable_pdl(config.execution.enable_pdl, self.device)
        self.kind = activation_kind(config.activation)
        routing = config.routing
        self.local_experts = config.experts.local_num_experts or routing.num_experts
        self.shared_experts = config.experts.num_fused_shared_experts
        self.total_experts = self.local_experts + self.shared_experts
        self.top_k = routing.top_k + self.shared_experts
        self._biased_sigmoid = routing.method in (
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.MiniMax2,
        )
        self._route_scale = (
            routing.routed_scaling_factor
            if routing.routed_scaling_factor is not None
            else 1.0
        )
        self._supports_logits = (
            self._backend_config.supports_logits(self.arch, routing.method)
            and self.local_experts == routing.num_experts
            # RoutingCustomPolicy.cuh caps SigmoidBias at 1024 experts, softmax at 2048.
            and (not self._biased_sigmoid or self.local_experts <= 1024)
            and not self.shared_experts
            and (
                (routing.n_group, routing.topk_group) == (None, None)
                or (
                    self._biased_sigmoid
                    and (routing.n_group, routing.topk_group) == (1, 1)
                )
            )
            and (self._biased_sigmoid or self._route_scale == 1.0)
        )
        backend = config.backend.candidates[0]
        self.automatic_tactics = not backend.tactics
        self.tactics = backend.tactics or self._get_tactics()
        self._accepted_shapes = {}
        self._workspaces = {}
        self._valid = {}
        self._default_tactics = {}

    def _get_tactics(self):
        raise NotImplementedError

    @property
    def _blocked_weights(self):
        return False

    def _pack_scales(self, act, view):
        raise NotImplementedError

    def _can_route_logits(self, act, view):
        return (
            self._supports_logits
            and (act.routing_bias is not None) == self._biased_sigmoid
            and view.get("expert_map") is None
        )

    def accepts(self, act, weights):
        return super().accepts(act, weights) and (
            act.routing_input_mode != RoutingInputMode.FromLogits
            or self._can_route_logits(act, weights.get_view(self.backend_key))
        )

    def _launch_scales(self, x_scale, w1_scale, w2_scale):
        raise NotImplementedError

    def _check_support(self):
        super()._check_support()
        if not self._backend_config.supported(self.arch):
            raise NotImplementedError(
                f"{self.backend_key} does not support SM{self.arch}"
            )
        if not self.config.finalize.do_finalize:
            raise NotImplementedError(
                "Colonels kernels always finalize the weighted output"
            )
        if self.config.quant.swizzled_scale_factors:
            raise NotImplementedError("Colonels requires linear block scales")
        if (
            min(
                self.config.routing.top_k,
                self.config.routing.num_experts,
                self.config.experts.intermediate_size,
            )
            <= 0
        ):
            raise ValueError("Routing and expert dimensions must be positive")
        if self.config.routing.top_k > self.config.routing.num_experts:
            raise ValueError("top_k must not exceed the number of routed experts")
        if self.top_k > 32 or self.total_experts > 2048:
            raise NotImplementedError(
                "FlashInfer sorting requires top_k <= 32 and experts <= 2048"
            )
        if (
            self.local_experts <= 0
            or self.config.experts.local_expert_offset < 0
            or (
                self.local_experts + self.config.experts.local_expert_offset
                > self.config.routing.num_experts
            )
        ):
            raise ValueError("Invalid local expert shard")
        allowed = set(self._get_tactics())
        if any(t not in allowed for t in self.tactics):
            raise ValueError(
                "Colonels tactic is outside the architecture's kernel catalogue"
            )

    def _build(self):
        from . import runtime

        self.runtime = runtime
        self._empty = torch.empty(0, device=self.device)
        self._gemv_experts = torch.zeros(1, device=self.device, dtype=torch.int32)
        self._gemv_count = torch.zeros(1, device=self.device, dtype=torch.int32)

    def _accepts_shape(self, act):
        num_tokens, hidden_size = act.hidden_states_q.shape
        key = (hidden_size, self._allows_gemv(num_tokens))
        if key not in self._accepted_shapes:
            self._accepted_shapes[key] = any(
                self._candidate_tactics(num_tokens, hidden_size)
            )
        return self._accepted_shapes[key]

    def _cache_key_extras(self):
        return super()._cache_key_extras() + (
            self.arch,
            tuple(self.tactics),
            self._enable_pdl,
        )

    def _input_cache_key_extras(self, inputs):
        # Profiles preserve dtype even when top_k == num_experts makes shapes identical.
        return ("precomputed" if inputs[2].dtype == torch.int32 else "logits",)

    def _workspace(self, num_tokens, hidden_size):
        # The sorter uses the current batch size, independently of buffer capacity.
        capacity = self.config.execution.tune_max_num_tokens
        key = (capacity, hidden_size)
        if key not in self._workspaces:
            # Profiling captures on a different stream from the warmup. Keeping a
            # graph-pool allocation here would outlive the profiling graph.
            with torch.cuda.device(self.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Warm the Colonels workspace before CUDA graph capture"
                    )
            blocks = {t.block_m for t in self.tactics if t.variant != "bf16_gemv"}
            if not blocks and self._supports_logits:
                # Even a GEMV-only search needs the fused router's tile metadata.
                blocks.add(self.tactics[0].block_m)
            self._workspaces[key] = self.runtime.Workspace(
                capacity,
                hidden_size,
                self.config.experts.intermediate_size,
                self.total_experts,
                self.top_k,
                blocks,
                self.device,
                needs_scratch=False,
            )
        return self._workspaces[key]

    def _prepare_tuning_inputs(self, inputs, *, topk_ids, expert_map):
        m = inputs[1].shape[0]
        routed_k = self.config.routing.top_k
        num_experts = self.config.routing.num_experts
        # Exclude the fixed shared slots when checking route concentration.
        init_ids = (
            make_repeating_tensor_initializer(
                topk_ids[:, :routed_k], num_experts=num_experts, packed=False
            )
            if topk_ids.numel()
            else moe_topk_ids_init(num_experts, packed=False)
        )
        ids = inputs[2][:, :routed_k]
        ids.copy_(init_ids(ids.shape, ids.dtype, ids.device))
        inputs[3][:, :routed_k].fill_(1.0 / routed_k)
        if inputs[2].shape[1] > routed_k:
            inputs[2][:, routed_k:].copy_(
                torch.arange(
                    num_experts,
                    num_experts + self.shared_experts,
                    dtype=torch.int32,
                    device=self.device,
                )
            )
            inputs[3][:, routed_k:].fill_(1.0)
        if expert_map is not None:
            inputs[9].copy_(expert_map)
        self._workspace(m, inputs[1].shape[1])
        return inputs

    def _pack_activation(self, act, view):
        x = act.hidden_states_q
        if x.device != self.device or x.ndim != 2 or not x.is_contiguous():
            raise ValueError(
                "Expected contiguous CUDA activations on the runner device"
            )
        if x.dtype != self._dtype:
            raise ValueError("Unexpected Colonels activation dtype")
        m = x.shape[0]
        if m > self.config.execution.tune_max_num_tokens:
            raise ValueError("Token count exceeds tune_max_num_tokens")
        if act.routing_input_mode == RoutingInputMode.FromLogits:
            if not self._can_route_logits(act, view):
                raise ValueError("Unsupported Colonels routing from logits")
            _validate_logits_inputs(act, m, self.total_experts, self.backend_key)
            return (
                x,
                act.routing_logits,
                x.new_empty((m, self.top_k), dtype=torch.bfloat16),
            )

        if act.topk_ids is None or act.topk_ids.ndim != 2:
            raise ValueError("Expected two-dimensional top-k IDs")
        routes = act.topk_ids.shape[1]
        if routes not in (self.config.routing.top_k, self.top_k):
            raise ValueError("Expected routed top_k or top_k + shared expert slots")
        _validate_prerouted_inputs(
            act,
            m,
            routes,
            self.backend_key,
            allowed_weights_dtypes=(
                (torch.float32, torch.bfloat16)
                if act.routing_input_mode is RoutingInputMode.UnpackedPrecomputed
                else (torch.float32,)
            ),
            require_contiguous=True,
        )
        return x, act.topk_ids, act.topk_weights

    def pack_inputs(self, act, weights):
        self._require_built()
        self._validate_pack_contract(act)
        v = weights.get_view(self.backend_key)
        x, routing_input, route_weights = self._pack_activation(act, v)
        m, h = x.shape
        if v.get("activation") != self.config.activation:
            raise ValueError("Prepared weights and layer activation must match")
        i = self.config.experts.intermediate_size
        if v.get("blocked_weights", False) != self._blocked_weights:
            raise ValueError("Prepare Colonels weights on the layer's target device")
        expected = (
            (self.total_experts, i * (2 if self.config.activation.is_gated else 1), h),
            (self.total_experts, h, i),
        )
        for t, shape in zip((v["w1"], v["w2"]), expected, strict=True):
            if (
                tuple(t.shape) != shape
                or t.dtype != x.dtype
                or t.device != self.device
                or not t.is_contiguous()
            ):
                raise ValueError(f"Invalid Colonels prepared weight; expected {shape}")
        expert_map = v.get("expert_map")
        if expert_map is not None:
            if (
                expert_map.shape != (self.config.routing.num_experts,)
                or expert_map.dtype != torch.int32
                or expert_map.device != self.device
                or not expert_map.is_contiguous()
                or v.get("expert_map_max", self.local_experts) >= self.local_experts
            ):
                raise ValueError(
                    "Invalid global-to-local expert_map in prepared weights"
                )
            if self.config.experts.local_expert_offset:
                raise ValueError(
                    "Use local_expert_offset=0 with an explicit expert_map"
                )
        scales = self._pack_scales(act, v)
        self._workspace(m, h)
        bucket = map_to_hybrid_bucket(m, self.config.execution.tune_max_num_tokens)
        specs = [
            DynamicTensorSpec(
                input_idx=self._tuning_input_idx,
                dim_idx=self._tuning_dim_idx,
                gen_tuning_buckets=(bucket,),
                map_to_tuning_buckets=make_hybrid_bucket_mapper(
                    self.config.execution.tune_max_num_tokens
                ),
            )
        ]
        tuning = TuningConfig(dynamic_tensor_specs=tuple(specs), use_cuda_graph=True)
        if act.routing_input_mode == RoutingInputMode.FromLogits:
            # Consecutive layers read different expert weights during decode.
            tuning.use_cold_l2_cache = True

            # Profiles are deep-copied. A closure preserves the identity of
            # real logits without cloning the source for every bucket.
            def init_logits(shape, dtype, device):
                return _tuning_logits(shape, dtype, device, source=routing_input)

            tuning.tensor_initializers = ((2, init_logits),)
        else:
            tuning.inputs_pre_hook = partial(
                self._prepare_tuning_inputs,
                topk_ids=act.topk_ids,
                expert_map=expert_map,
            )
        # FromLogits uses a global bias vector. Precomputed routes can use a
        # global-to-local expert map instead. Both are static across token buckets.
        routing_aux = act.routing_bias if act.routing_bias is not None else expert_map
        return _Inputs(
            [
                self._prepare_bf16_output(act, h),
                x,
                routing_input,
                route_weights,
                v["w1"],
                v["w2"],
                *scales,
                routing_aux if routing_aux is not None else self._empty,
            ],
            tuning,
        )

    def _routes(self, ids, weights, expert_map):
        offset = self.config.experts.local_expert_offset
        if not offset and not expert_map.numel() and not self.shared_experts:
            # The sorter and GEMV already discard IDs outside the local expert range.
            return ids, weights
        if expert_map.numel():
            valid = (ids >= 0) & (ids < expert_map.numel())
            local = expert_map[ids.clamp(0, expert_map.numel() - 1).long()]
            local = torch.where(valid, local, -1)
        else:
            local = ids - offset
        local = torch.where((local >= 0) & (local < self.local_experts), local, -1)
        if self.shared_experts and ids.shape[1] == self.config.routing.top_k:
            shared = torch.arange(
                self.local_experts,
                self.total_experts,
                device=ids.device,
                dtype=torch.int32,
            ).expand(ids.shape[0], -1)
            local = torch.cat((local, shared), dim=1)
            weights = torch.cat((weights, weights.new_ones(shared.shape)), dim=1)
        elif self.shared_experts:
            shared_id = ids - self.config.routing.num_experts
            local = torch.where(
                (shared_id >= 0) & (shared_id < self.shared_experts),
                shared_id + self.local_experts,
                local,
            )
        return local, weights

    def _run(self, inputs, tactic):
        with torch.cuda.device(self.device):
            return self._run_on_device(inputs, tactic)

    def _run_on_device(self, inputs, tactic):
        out, x, routes, weights, w1, w2, xs, s1, s2, routing_aux = inputs
        if x.shape[0] == 0:
            out.zero_()
            return True
        workspace = self._workspace(*x.shape)
        if is_in_profile_measurement() and torch.cuda.is_current_stream_capturing():
            # We run routing and output zero on 2 streams
            # in profiling this is captured into a graph
            # and graph with two nodes start slower leading
            # to bad choices in autotuning
            delay_kernel(0)
        gemv = tactic.variant == "bf16_gemv"
        # Keep the FP8 scale transpose and output clear out of the sort -> GEMM chain.
        xs, s1, s2 = self._launch_scales(xs, s1, s2)
        clear = None
        if not gemv and (self.arch == 103 or self._enable_pdl):
            clear = self.runtime.prepare_output_clear(out, routes, weights, routing_aux)
        if routes.dtype == torch.int32:
            ids, weights = self._routes(routes, weights, routing_aux)
            routing = (
                (ids, self._gemv_experts, self._gemv_count)
                if gemv
                else workspace.sort(
                    ids,
                    weights,
                    self.total_experts,
                    tactic.block_m,
                    enable_pdl=self._enable_pdl,
                )
            )
        else:
            routing = workspace.route(
                routes,
                weights,
                None if gemv else tactic.block_m,
                bias=routing_aux if self._biased_sigmoid else None,
                scale=self._route_scale,
                enable_pdl=self.config.execution.enable_pdl,
            )
        scratch = None
        if "gmem" in tactic.variant:
            # Keep scratch launch-local so the allocator can reuse it across
            # layers on this stream, including within a captured graph.
            scratch = self.runtime.allocate_scratch(
                self.config.experts.intermediate_size, self.device, tactic.block_m
            )
        return self.runtime.launch(
            tactic,
            self.kind,
            x,
            w1,
            w2,
            routing,
            weights,
            out,
            scratch=scratch,
            output_clear=clear,
            enable_pdl=self._enable_pdl,
            x_scale=xs,
            w1_scale=s1,
            w2_scale=s2,
            clamp=self.config.activation.limit
            if isinstance(self.config.activation, ClampedReLU2)
            else 0.5,
        )

    def _allows_gemv(self, num_tokens):
        return not self.automatic_tactics or num_tokens <= GEMV_MAX_BATCH_SIZE

    def _candidate_tactics(self, num_tokens, hidden_size):
        allow_gemv = self._allows_gemv(num_tokens)
        return (
            t
            for t in self.tactics
            if (allow_gemv or t.variant != "bf16_gemv")
            and t.supports_shape(
                hidden_size,
                self.config.experts.intermediate_size,
                self.config.activation.is_gated,
            )
        )

    def _tuning_candidates(self, num_tokens, hidden_size):
        candidates = self._candidate_tactics(num_tokens, hidden_size)
        # Four-CTA GMEM can win on large prefills even across multiple waves.
        if (
            not self.automatic_tactics
            or num_tokens > 256
            or get_device_sm_count(self.device) != 152
        ):
            return list(candidates)

        routes = num_tokens * self.config.routing.top_k
        active = min(self.local_experts, routes)

        def max_tiles(bm):
            # The first route opens a tile. Each additional tile costs BM
            # routes, with at most one route per token to any expert.
            extra = min((routes - active) // bm, active * ((num_tokens - 1) // bm))
            return active + extra + self.shared_experts * ceil_div(num_tokens, bm)

        # On a 152-SM GB300, cluster placement limits four-CTA GMEM to 36
        # tiles per wave. Keep it when even one CTA per tile could spill.
        return [
            t
            for t in candidates
            if not (
                t.variant == "bf16_sm100_gmem_persistent"
                and t.clusters == 4
                and 36 < max_tiles(t.block_m) <= 152
            )
        ]

    def get_valid_tactics(self, inputs, profile):
        self._require_built()
        key = (*inputs[1].shape, inputs[2].dtype != torch.int32)
        if key not in self._valid:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm Colonels before CUDA graph capture")
            candidates = self._tuning_candidates(*inputs[1].shape)
            if key[0]:
                self.runtime.precompile_kernels(candidates, self.kind, self.arch)
            self._valid[key] = [
                tuple(asdict(t).values()) for t in candidates if self._run(inputs, t)
            ]
        return self._valid[key]

    def precompile_tactics(self, inputs, tactics, profile, **kwargs):
        # get_valid_tactics also checks runtime resource limits outside capture.
        # therefore we need to have it compiled there and at this point we just
        # return that compilatinon is done
        return True

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        self._require_built()
        if tactic == -1:
            num_tokens, hidden_size = inputs[1].shape
            # Empty batches do not test kernel resource limits; keep them separate.
            bucket = (
                map_to_hybrid_bucket(
                    num_tokens, self.config.execution.tune_max_num_tokens
                )
                if num_tokens
                else 0
            )
            key = (bucket, hidden_size, inputs[2].dtype != torch.int32)
            cached = self._default_tactics.get(key)
            if cached is not None:
                if self._run(inputs, cached):
                    return inputs[0]
                del self._default_tactics[key]
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm Colonels before CUDA graph capture")
            for candidate in self._candidate_tactics(num_tokens, hidden_size):
                if candidate != cached and self._run(inputs, candidate):
                    self._default_tactics[key] = candidate
                    return inputs[0]
            raise NotImplementedError(
                "No Colonels tactic supports this shape and device"
            )
        tactic = ColonelsTactic(*tactic)
        if not self._run(inputs, tactic):
            raise RuntimeError(f"Selected Colonels tactic cannot launch: {tactic}")
        return inputs[0]


class ColonelsRunnerBF16(ColonelsRunner):
    backend_key = "colonels_bf16"
    supported_quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)
    supported_activation_classes: ClassVar[tuple[type[ActivationConfig], ...]] = (
        SwiGLU,
        ReLU2,
        ClampedReLU2,
    )
    _backend_config = ColonelsBf16Config
    _dtype = torch.bfloat16

    def _get_tactics(self):
        return get_colonels_tactics(self.arch, activation=self.config.activation)

    @property
    def _blocked_weights(self):
        return self.arch == 103

    def _pack_scales(self, act, view):
        if act.hidden_states_scale is not None:
            raise ValueError("BF16 activations must not have a scale tensor")
        return self._empty, self._empty, self._empty

    def _launch_scales(self, x_scale, w1_scale, w2_scale):
        return None, None, None


class ColonelsRunnerFP8(ColonelsRunner):
    backend_key = "colonels_fp8_block"
    supported_quant_variants = ((QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),)
    supported_activation_classes = (SwiGLU,)
    _backend_config = ColonelsFp8BlockConfig
    _dtype = torch.float8_e4m3fn
    _tuning_input_idx = (0, 1, 2, 3, 6)
    _tuning_dim_idx = (0, 0, 0, 0, 1)

    def _get_tactics(self):
        return get_colonels_tactics(self.arch, fp8=True)

    def _pack_scales(self, act, view):
        m, h = act.hidden_states_q.shape
        scale = act.hidden_states_scale
        if (
            scale is None
            or tuple(scale.shape) != (h // 128, m)
            or scale.dtype != torch.float32
            or scale.device != self.device
        ):
            raise ValueError(
                "Expected canonical FP8 scales float32 [hidden/128, tokens]"
            )
        return scale, view["w1_scale"], view["w2_scale"]

    def _launch_scales(self, x_scale, w1_scale, w2_scale):
        return x_scale.T.contiguous(), w1_scale, w2_scale
